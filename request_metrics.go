package main

import (
	"bytes"
	"encoding/json"
	"mime"
	"net/http"
)

type inferenceStats struct {
	Input   *int     `json:"input_tokens,omitempty"`
	Prefill *float64 `json:"prefill_tps,omitempty"`
	Decode  *float64 `json:"decode_tps,omitempty"`
}

type usageFields struct {
	Prompt *int `json:"prompt_tokens"`
	Input  *int `json:"input_tokens"`
}

type timingFields struct {
	Prompt    *float64 `json:"prompt_per_second"`
	Decode    *float64 `json:"predicted_per_second"`
	Read      *int     `json:"prompt_n"`
	Cache     *int     `json:"cache_n"`
	Predicted *int     `json:"predicted_n"`
	PromptMs  float64  `json:"prompt_ms"`
	DecodeMs  float64  `json:"predicted_ms"`
}

func tokenRate(rate *float64, count *int, ms float64) *float64 {
	if rate != nil && *rate >= 0 {
		return rate
	}
	if count == nil || *count < 0 || ms <= 0 {
		return nil
	}
	v := round1(float64(*count) * 1000 / ms)
	return &v
}

// Owned by one HTTP handler. It observes copies of successful writes and never
// changes response bytes, buffering or flushing on the client connection.
type responseObserver struct {
	media string
	buf   []byte
	event []byte
	skip  bool
	stats inferenceStats
}

const maxJSONObservation = 2 << 20
const maxSSEEvent = 128 << 10

func (o *responseObserver) observe(p []byte, h http.Header) {
	if o.media == "" {
		o.media, _, _ = mime.ParseMediaType(h.Get("Content-Type"))
		if o.media == "" || h.Get("Content-Encoding") != "" && h.Get("Content-Encoding") != "identity" {
			o.media = "skip"
		}
	}
	switch o.media {
	case "application/json":
		if len(o.buf)+len(p) <= maxJSONObservation {
			o.buf = append(o.buf, p...)
		} else {
			o.buf = nil
			o.media = "skip"
		}
	case "text/event-stream":
		for len(p) > 0 {
			line, rest, found := bytes.Cut(p, []byte{'\n'})
			if !o.skip {
				if len(o.buf)+len(o.event)+len(line) > maxSSEEvent {
					o.skip = true
					o.event = o.event[:0]
				} else {
					o.buf = append(o.buf, line...)
				}
			}
			if !found {
				return
			}
			// Oversized events are skipped through the next blank line.
			if o.skip {
				if len(o.buf) == 0 && len(bytes.TrimSuffix(line, []byte{'\r'})) == 0 {
					o.skip = false
				}
			} else {
				o.sseLine(o.buf)
			}
			o.buf = o.buf[:0]
			p = rest
		}
	}
}

func (o *responseObserver) sseLine(line []byte) {
	line = bytes.TrimSuffix(line, []byte{'\r'})
	if len(line) == 0 {
		o.parse(o.event)
		o.event = o.event[:0]
	} else if data, ok := bytes.CutPrefix(line, []byte("data:")); ok {
		o.event = append(o.event, data...)
		o.event = append(o.event, '\n')
	}
}

func (o *responseObserver) finish() inferenceStats {
	switch o.media {
	case "application/json":
		o.parse(o.buf)
	case "text/event-stream":
		if !o.skip {
			o.sseLine(o.buf)
			o.sseLine(nil)
		}
	}
	return o.stats
}

func (o *responseObserver) parse(p []byte) {
	if !bytes.Contains(p, []byte(`"usage"`)) && !bytes.Contains(p, []byte(`"timings"`)) {
		return
	}
	var doc struct {
		Usage    *usageFields  `json:"usage"`
		Timings  *timingFields `json:"timings"`
		Response *struct {
			Usage *usageFields `json:"usage"`
		} `json:"response"`
	}
	if json.Unmarshal(p, &doc) != nil {
		return
	}
	if doc.Usage == nil && doc.Response != nil {
		doc.Usage = doc.Response.Usage
	}
	if u := doc.Usage; u != nil {
		input := u.Prompt
		if input == nil {
			input = u.Input
		}
		if input != nil && *input >= 0 {
			o.stats.Input = input
		}
	}
	if t := doc.Timings; t != nil {
		if rate := tokenRate(t.Prompt, t.Read, t.PromptMs); rate != nil {
			o.stats.Prefill = rate
		}
		if rate := tokenRate(t.Decode, t.Predicted, t.DecodeMs); rate != nil {
			o.stats.Decode = rate
		}
		if o.stats.Input == nil && t.Read != nil && t.Cache != nil && *t.Read >= 0 && *t.Cache >= 0 {
			n := *t.Read + *t.Cache
			o.stats.Input = &n
		}
	}
}
