package main

import "testing"

func TestMayaLive(t *testing.T) {
	b := new(backendStats)
	if !applyStrata(b, []byte(`{"engine":{"maya_version":"1.2.32","engine_kind":"nemochonk"},"live":{"state":"generating","active":2,"writing":2,"tok_s":46.8,"slots":[{"slot":2,"state":"generating","generated":178,"tok_s":21.1},{"slot":7,"state":"generating","generated":222,"tok_s":25.7}]}}`)) || b.Engine != "maya" || b.Processing != 2 || len(b.Slots) != 2 || b.Generating != 2 || b.Slots[0].TPS == nil || *b.Slots[0].TPS != 21.1 || *b.Slots[1].TPS != 25.7 {
		t.Fatalf("engine=%s processing=%d slots=%d", b.Engine, b.Processing, len(b.Slots))
	}
}
func TestMayaNoSlots(t *testing.T) {
	b := new(backendStats)
	applyStrata(b, []byte(`{"engine":{"maya_version":"1.2.32"},"live":{"state":"generating","active":2,"writing":2,"tok_s":46.8}}`))
	if b.Engine != "maya" || b.Processing != 2 || b.Generating != 2 || len(b.Slots) != 0 {
		t.Fatalf("engine=%s processing=%d slots=%d", b.Engine, b.Processing, len(b.Slots))
	}
}
func TestMayaMixed(t *testing.T) {
	b := new(backendStats)
	if !applyStrata(b, []byte(`{"engine":{"maya_version":"1.2.32","max_context":1048576},"live":{"state":"reading","active":2,"writing":1,"slots":[{"slot":21,"state":"generating","prompt_tokens":350000,"generated":500,"tok_s":19.2},{"slot":22,"state":"reading","prompt_read":43000,"prompt_tokens":90000,"tok_s":648.1}]}}`)) || b.Prompting != 1 || b.Generating != 1 || b.Slots[0].PromptTotal != 350000 || *b.GenLiveTPS != 19.2 || *b.PrefillLiveTPS != 648.1 || *b.Slots[1].PromptRead != 43000 {
		t.Fatalf("mixed: %+v", b)
	}
}
func TestMayaReading(t *testing.T) {
	b := new(backendStats)
	applyStrata(b, []byte(`{"engine":{"maya_version":"1.2.32"},"live":{"state":"reading","active":2,"slots":[{"slot":3,"state":"reading","tok_s":638.2},{"slot":4,"state":"reading","tok_s":675.1}]}}`))
	if b.Prompting != 2 || *b.PrefillLiveTPS != 1313.3 || *b.GenLiveTPS != 0 {
		t.Fatalf("reading: %+v", b)
	}
	if sumMayaRates([]slotStats{{State: "gen"}}, "gen") != nil {
		t.Fatal("missing data")
	}
}
