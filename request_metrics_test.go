package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestObservationPerResponse(t *testing.T) {
	const data = `{"usage":{"prompt_tokens":1500},"timings":{"cache_n":1000,"prompt_n":500,"prompt_ms":250,"predicted_per_second":80}}`
	for _, tc := range []struct{ media, body string }{
		{"application/json", data},
		{"text/event-stream", "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\r\n\r\ndata: " + data + "\r\n\r\ndata: [DONE]\r\n\r\n"},
		{"text/event-stream", "data: " + strings.Repeat("x", maxSSEEvent+1) + "\n\ndata: " + data + "\n\n"},
	} {
		h := http.Header{"Content-Type": {tc.media}}
		rec := httptest.NewRecorder()
		rec.Header().Set("Content-Type", tc.media)
		w := &statusWriter{ResponseWriter: rec, observer: &responseObserver{}}
		for n := 0; n < len(tc.body); n += 7 {
			w.Write([]byte(tc.body[n:min(n+7, len(tc.body))]))
		}
		s := w.observer.finish()
		if rec.Body.String() != tc.body || s.Input == nil || *s.Input != 1500 || s.Prefill == nil || *s.Prefill != 2000 || s.Decode == nil || *s.Decode != 80 {
			t.Fatalf("observation or pass-through failed for %s: %+v", h, s)
		}
	}
	var a, b responseObserver
	h := http.Header{"Content-Type": {"application/json"}}
	a.observe([]byte(`{"usage":{"prompt_tokens":0}}`), h)
	b.observe([]byte(`{"choices":[{"message":{"timings":{"predicted_per_second":800}}}]}`), h)
	if x := a.finish(); x.Input == nil || *x.Input != 0 || x.Decode != nil {
		t.Fatal(x)
	}
	if x := b.finish(); x.Input != nil || x.Decode != nil {
		t.Fatal(x)
	}
}

func TestPrefillMeanOnlyDuringReading(t *testing.T) {
	for _, phase := range []string{"reading", "generating", "idle"} {
		b := &backendStats{}
		applyStrata(b, []byte(`{"engine":{},"live":{"state":"`+phase+`","prefill_tok_s_mean":580.1}}`))
		if phase == "reading" {
			if b.PrefillLiveTPS == nil || *b.PrefillLiveTPS != 580.1 {
				t.Fatal("missing engine rate")
			}
		} else if b.PrefillLiveTPS != nil {
			t.Fatal("stale engine rate")
		}
	}
}

func TestJournalRecordsBackendResponse(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Write([]byte("data: {\"choices\":[]}\n\n"))
		w.(http.Flusher).Flush()
		w.Write([]byte("data: {\"usage\":{\"prompt_tokens\":120},\"timings\":{\"prompt_per_second\":245,\"predicted_per_second\":31}}\n\ndata: [DONE]\n\n"))
	}))
	defer backend.Close()
	c := &Config{BackendAddr: strings.TrimPrefix(backend.URL, "http://"), Models: []*ModelDef{{Name: "a"}}}
	if err := c.buildTable(); err != nil {
		t.Fatal(err)
	}
	s := &server{cfg: c, reqs: newReqLog(), idle: newClosedChan(), current: "a", loadedDef: c.Models[0]}
	s.proxy = newProxy(s)
	r := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"a","stream":true}`))
	r.Header.Set("X-Client-Name", "Hermes")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, r)
	e := s.reqs.snapshot().Recent[0]
	if rec.Code != 200 || !strings.HasSuffix(rec.Body.String(), "data: [DONE]\n\n") || e.Input == nil || *e.Input != 120 || e.Prefill == nil || *e.Prefill != 245 || e.Decode == nil || *e.Decode != 31 || e.Client != "Hermes" {
		t.Fatalf("response %d, entry %+v", rec.Code, e)
	}
}
