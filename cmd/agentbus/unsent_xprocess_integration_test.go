//go:build integration

package main

// The cost cap of issue #309/#315, across real processes: control and a
// separate runner, a model call going from the fake agent through the
// runner's own gateway to a fake vendor at a fixed loopback address.
// CodeRabbit's outstanding finding on #315 (gateway/unsent_test.go) is that
// the existing unsent coverage runs the gateway and the cost cap each in one
// process (relayFor, or a jobs test that appends an Unsent event by hand):
// neither proves the gateway's own mark reaches control over the runner
// protocol and the cost cap reads it there. These two tests do: the vendor's
// address either refuses the call outright or answers it, and the event each
// one reads back afterwards is the one control recorded for that call, never
// one the test constructed itself.
//
// Each case is its own tree (its own control and runner, its own session),
// kept apart rather than chained into one: a call made on a turn's own login
// (every call here) reaches control only once the runner forwards its
// record, not necessarily by the moment the turn that made the call answers,
// so a single tree that asked right after making its own call could see an
// empty cost either way and not exercise the fix at all. Giving each
// assertion its own turn to read back from, after waiting for it to land, is
// what keeps this honest.

import (
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/staysup/agentbus/gateway"
)

// newDownVendor is a loopback address nothing listens on: a call to it fails
// on the dial, as a real outage does.
func newDownVendor(t *testing.T) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := l.Addr().String()
	l.Close() // down from here: a call to addr fails on the dial
	return "http://" + addr
}

// newUpVendor is a fake vendor already listening, answering every call with
// body.
func newUpVendor(t *testing.T, body string) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, body)
	})}
	t.Cleanup(func() { srv.Close() })
	go srv.Serve(l)
	return "http://" + l.Addr().String()
}

// unsentEvent is one of control's events, read straight off GET
// /api/v0/sessions/{id}/events: the raw fields CostOfTurns and the gateway's
// own mark use, never re-derived.
type unsentEvent struct {
	Kind         string   `json:"kind"`
	Error        string   `json:"error,omitempty"`
	Status       int      `json:"status,omitempty"`
	Unsent       bool     `json:"unsent,omitempty"`
	CostComplete *bool    `json:"cost_complete,omitempty"`
	CostUSD      *float64 `json:"cost_usd,omitempty"`
}

// modelResponses is session's model.responded events, oldest first, over
// control's API: what this test checks against, never what it wrote.
func (x *xproc) modelResponses(session string) []unsentEvent {
	x.t.Helper()
	code, b := x.get("/api/v0/sessions/" + session + "/events")
	if code != 200 {
		x.t.Fatalf("GET events: %d %s", code, b)
	}
	var page struct {
		Events []unsentEvent `json:"events"`
	}
	if err := json.Unmarshal(b, &page); err != nil {
		x.t.Fatalf("events: %v: %s", err, b)
	}
	var out []unsentEvent
	for _, e := range page.Events {
		if e.Kind == "model.responded" {
			out = append(out, e)
		}
	}
	return out
}

// waitTurnFinished waits until turn's state is finished.
func (x *xproc) waitTurnFinished(turn string) {
	x.t.Helper()
	waitFor(x.t, "turn "+turn+" to finish", func() bool {
		_, b := x.get("/api/v0/turns/" + turn)
		return strings.Contains(string(b), `"state":"finished"`)
	})
}

// setCostCap sets [limits] max_cost_usd_per_tree over the API, as a person
// would in Settings, Limits.
func (x *xproc) setCostCap(usd float64) {
	x.t.Helper()
	body, _ := json.Marshal(map[string]any{"limits": map[string]any{"max_cost_usd_per_tree": usd}})
	req, _ := http.NewRequest("PATCH", x.base+"/api/v0/settings/permissions", strings.NewReader(string(body)))
	req.Header.Set("Authorization", "Bearer "+x.tok)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("If-Match", "*")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		x.t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		x.t.Fatalf("set the cost cap: %d", resp.StatusCode)
	}
}

// askEnv is the agent env common to both tests: one model call, then (on a
// turn whose prompt is "ask someone") an ask through the API with the turn's
// own token, its answer written to asked. The resume stdout lets a later
// turn in the same session continue it by the vendor's own resume, which the
// fake agent needs to run (and so make its own call and ask) a second time.
func askEnv(asked string) []string {
	return []string{
		"ABTEST_FAKE_CALL=1",
		`ABTEST_FAKE_ASK={"agent":"claude","prompt":"quick"}`,
		"ABTEST_FAKE_ASKED=" + asked,
		`ABTEST_FAKE_STDOUT={"type":"result","subtype":"success","result":"done","session_id":"fake-resume-1"}`,
	}
}

// claudeReplyNoUsage is a completed vendor reply with no usage at all: the
// vendor answered, so the call is not unsent, and its cost is unknown
// (store.ErrCostUnknown), never zero (reviews of #315).
const claudeReplyNoUsage = `{"type":"message","model":"claude-x","role":"assistant","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn"}`

// A real failed dial, recorded by control for a call from a separate runner
// process, is marked Unsent there and costs its tree nothing: asked work
// under an active cost cap is admitted while that is the tree's only call.
// Issue #309, CodeRabbit on gateway/unsent_test.go, reviews of #315.
func TestXProcConfirmedUnsentAdmitsAskedWork(t *testing.T) {
	x := startServerEnv(t, []string{"AGENTBUS_TEST_UPSTREAM=" + newDownVendor(t)}, "claude")
	x.setCostCap(0.05)

	asked := filepath.Join(t.TempDir(), "asked")
	x.setAgentEnv(askEnv(asked)...)
	folder := t.TempDir()
	x.addRunner("far", folder)
	fs := x.folders()

	// A first turn's own call, which fails on the dial.
	code, warmUp := x.startTurnX(map[string]any{"agent": "claude", "folder_ref": fs[0].Ref,
		"machine": fs[0].Machine, "prompt": "warm up", "isolate": false})
	if code/100 != 2 || warmUp.Session == "" {
		t.Fatalf("warm up: %d %+v", code, warmUp)
	}
	root := warmUp.Session
	x.waitTurnFinished(warmUp.Turn)

	// The call ran on the turn's own login: the runner's own gateway recorded
	// it and forwards it to control in its own time (RecordBatch), not
	// necessarily by the moment the turn itself finished. Only once this
	// wait is satisfied does the ask below have a tree whose only call is a
	// confirmed one, rather than one the record has not caught up with yet.
	var calls []unsentEvent
	waitFor(t, "the call in control's record", func() bool {
		calls = x.modelResponses(root)
		return len(calls) >= 1
	})
	if len(calls) != 1 || calls[0].Error != gateway.Unreached || !calls[0].Unsent {
		t.Fatalf("control's record of the call: %+v, want one call, %q, Unsent", calls, gateway.Unreached)
	}
	if calls[0].CostComplete != nil && *calls[0].CostComplete {
		t.Fatalf("a failed dial recorded with cost_complete true: %+v", calls[0])
	}

	// A second turn of the same session, in the same tree, whose own prompt
	// is "ask someone": the ask it makes is held to the cost cap of a tree
	// whose only call, now confirmed in the record, is a confirmed unsent one.
	code, second := x.startTurnX(map[string]any{"session": root, "agent": "claude", "prompt": "ask someone"})
	if code/100 != 2 || second.Turn == "" {
		t.Fatalf(`"ask someone": %d %+v`, code, second)
	}
	x.waitTurnFinished(second.Turn)

	waitFor(t, "the ask", func() bool { return fileHasContent(asked) })
	if got := readFile(t, asked); !strings.HasPrefix(got, "202 ") {
		t.Fatalf("the ask after a confirmed-unsent call: %s, want 202", got)
	}
}

// A reply the vendor sent, with no usage, is not marked Unsent there, so it
// leaves its tree's cost unknown, and asked work under an active cost cap is
// refused for it, saying the cost is not fully known. Issue #309, CodeRabbit
// on gateway/unsent_test.go, reviews of #315.
func TestXProcSentReplyWithoutUsageRefusesAskedWork(t *testing.T) {
	x := startServerEnv(t, []string{"AGENTBUS_TEST_UPSTREAM=" + newUpVendor(t, claudeReplyNoUsage)}, "claude")
	x.setCostCap(0.05)

	asked := filepath.Join(t.TempDir(), "asked")
	x.setAgentEnv(askEnv(asked)...)
	folder := t.TempDir()
	x.addRunner("far", folder)
	fs := x.folders()

	// A first turn's own call, sent and answered with no usage.
	code, warmUp := x.startTurnX(map[string]any{"agent": "claude", "folder_ref": fs[0].Ref,
		"machine": fs[0].Machine, "prompt": "warm up", "isolate": false})
	if code/100 != 2 || warmUp.Session == "" {
		t.Fatalf("warm up: %d %+v", code, warmUp)
	}
	root := warmUp.Session
	x.waitTurnFinished(warmUp.Turn)
	var calls []unsentEvent
	waitFor(t, "the call in control's record", func() bool {
		calls = x.modelResponses(root)
		return len(calls) >= 1
	})
	if len(calls) != 1 || calls[0].Unsent {
		t.Fatalf("control's record of the call: %+v, want one call, not Unsent", calls)
	}
	if calls[0].CostComplete != nil && *calls[0].CostComplete {
		t.Fatalf("a reply with no usage recorded as cost_complete true: %+v", calls[0])
	}

	// A second turn of the same session, in the same tree, whose own prompt
	// is "ask someone": the ask it makes is held to the cost cap of a tree
	// that already has one call whose cost is not fully known.
	code, second := x.startTurnX(map[string]any{"session": root, "agent": "claude", "prompt": "ask someone"})
	if code/100 != 2 || second.Turn == "" {
		t.Fatalf(`"ask someone": %d %+v`, code, second)
	}
	x.waitTurnFinished(second.Turn)

	waitFor(t, "the ask", func() bool { return fileHasContent(asked) })
	if got := readFile(t, asked); !strings.HasPrefix(got, "403 ") || !strings.Contains(got, "not fully known") {
		t.Fatalf("the ask once the tree's cost is unknown: %s, want 403 saying the cost is not fully known", got)
	}
}

func fileHasContent(path string) bool {
	b, err := os.ReadFile(path)
	return err == nil && len(b) > 0
}
