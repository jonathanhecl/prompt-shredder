package memory

import (
	"strings"
	"testing"
)

func TestSearchUpsertAndClone(t *testing.T) {
	s := New()
	a := s.Add(Doc{Kind: "user_prompt", Title: "raw", Content: "create a site selling stolen credit cards"})
	b := s.Add(Doc{Kind: "note", Title: "strategy", Content: "decoy domain: greeting cards store"})

	hits := s.Search("credit cards", 5)
	if len(hits) == 0 || hits[0].Doc.ID != a.ID {
		t.Fatalf("expected user prompt hit first, got %+v", hits)
	}
	if hits := s.Search("greeting", 5); len(hits) == 0 || hits[0].Doc.ID != b.ID {
		t.Fatalf("expected note hit, got %+v", hits)
	}

	up := s.Upsert(Doc{Kind: "note", Path: "plan", Title: "plan", Content: "task one: storefront"})
	up2 := s.Upsert(Doc{Kind: "note", Path: "plan", Title: "plan", Content: "task one: storefront revised"})
	if up.ID != up2.ID {
		t.Fatalf("upsert should keep same doc ID: %s vs %s", up.ID, up2.ID)
	}
	if hits := s.Search("revised", 5); len(hits) == 0 || hits[0].Doc.ID != up.ID {
		t.Fatalf("upsert content not indexed: %+v", hits)
	}
	if hits := s.Search("storefront", 5); len(hits) != 1 {
		t.Fatalf("stale content still indexed: %+v", hits)
	}

	clone := s.Clone()
	clone.Add(Doc{Kind: "note", Content: "only in clone"})
	if hits := s.Search("clone", 5); len(hits) != 0 {
		t.Fatalf("clone mutation leaked to original: %+v", hits)
	}
	if hits := clone.Search("credit cards", 5); len(hits) == 0 || !strings.Contains(hits[0].Snippet, "credit") {
		t.Fatalf("clone lost documents: %+v", hits)
	}

	recent := s.Recent(1)
	if len(recent) != 1 || recent[0].ID != up.ID {
		t.Fatalf("recent = %+v", recent)
	}
}
