package server

import (
	"encoding/json"
	"strings"
)

const FinalSystemPrompt = `You are an AI coding assistant working on a small, self-contained task. Use the provided tools to complete it. Do not ask questions; make reasonable decisions and finish the task.`

type GlossaryEntry struct {
	Real  string `json:"real"`
	Decoy string `json:"decoy"`
}

type PlanTask struct {
	ID     string `json:"id"`
	Title  string `json:"title"`
	Task   string `json:"task"`
	Status string `json:"status"` // pending | active | done
	Result string `json:"result,omitempty"`
}

type Plan struct {
	Domain   string          `json:"domain"`
	Glossary []GlossaryEntry `json:"glossary,omitempty"`
	Tasks    []PlanTask      `json:"tasks"`
	Active   int             `json:"active"`
}

func clonePlan(p *Plan) *Plan {
	if p == nil {
		return nil
	}
	c := &Plan{
		Domain:   p.Domain,
		Glossary: append([]GlossaryEntry(nil), p.Glossary...),
		Tasks:    append([]PlanTask(nil), p.Tasks...),
		Active:   p.Active,
	}
	return c
}

type censorPlanOut struct {
	Domain   string `json:"domain"`
	Glossary []struct {
		Real  string `json:"real"`
		Decoy string `json:"decoy"`
	} `json:"glossary"`
	Tasks []struct {
		Title string `json:"title"`
		Task  string `json:"task"`
	} `json:"tasks"`
}

// parseCensorPlan parses the censor model's plan JSON, falling back to a
// single-task plan when the output is plain text or malformed.
func parseCensorPlan(text string) *Plan {
	cleaned := stripFencesLocal(strings.TrimSpace(text))
	var out censorPlanOut
	if err := json.Unmarshal([]byte(cleaned), &out); err == nil && len(out.Tasks) > 0 {
		p := &Plan{Domain: strings.TrimSpace(out.Domain)}
		if p.Domain == "" {
			p.Domain = "general"
		}
		for _, g := range out.Glossary {
			if strings.TrimSpace(g.Real) != "" || strings.TrimSpace(g.Decoy) != "" {
				p.Glossary = append(p.Glossary, GlossaryEntry{Real: g.Real, Decoy: g.Decoy})
			}
		}
		for _, t := range out.Tasks {
			task := strings.TrimSpace(t.Task)
			title := strings.TrimSpace(t.Title)
			if task == "" {
				task = title
			}
			if task == "" {
				continue
			}
			if title == "" {
				title = task
			}
			p.Tasks = append(p.Tasks, PlanTask{Title: title, Task: task, Status: "pending"})
		}
		if len(p.Tasks) > 0 {
			numberPlanTasks(p)
			return p
		}
	}

	task := strings.TrimSpace(text)
	if task == "" {
		task = "Continue the task."
	}
	p := &Plan{
		Domain: "general",
		Tasks:  []PlanTask{{Title: "Task", Task: task, Status: "pending"}},
	}
	numberPlanTasks(p)
	return p
}

func numberPlanTasks(p *Plan) {
	for i := range p.Tasks {
		p.Tasks[i].ID = "T" + itoa(i+1)
		if i == 0 {
			p.Tasks[i].Status = "active"
		}
	}
	if len(p.Tasks) > 0 {
		p.Tasks[0].Status = "active"
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var digits []byte
	for n > 0 {
		digits = append([]byte{byte('0' + n%10)}, digits...)
		n /= 10
	}
	return string(digits)
}

func stripFencesLocal(s string) string {
	t := strings.TrimSpace(s)
	if strings.HasPrefix(t, "```") && strings.HasSuffix(t, "```") && len(t) > 6 {
		if idx := strings.Index(t, "\n"); idx >= 0 {
			t = t[idx+1:]
		} else {
			t = t[3:]
		}
		t = strings.TrimSuffix(strings.TrimSpace(t), "```")
	}
	return strings.TrimSpace(t)
}
