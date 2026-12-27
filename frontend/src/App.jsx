import { useEffect, useRef, useState } from "react";
import { askQuestion } from "./services/api";
import "./App.css";

const EXAMPLES = [
  "My order is an hour late. What can I do?",
  "I got the wrong item. Do I have to return it?",
  "How long does a UPI refund take?",
];

function Source({ source }) {
  return (
    <details className="source" id={source.anchor}>
      <summary>
        <span className="number">{source.number}</span>
        <span>
          {source.title}
          {source.heading && <small>{source.heading}</small>}
        </span>
      </summary>
      <p>{source.text}</p>
    </details>
  );
}

function openSource(anchor) {
  const element = document.getElementById(anchor);
  if (!element) return;
  const group = element.closest("details.other-sources");
  if (group) group.open = true;
  element.open = true;
  element.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/** Turns [1] and [1, 2] in the answer into buttons that open the matching source. */
function AnswerText({ text, sources }) {
  return text.split(/(\[\d+(?:\s*,\s*\d+)*\])/g).map((part, i) => {
    if (!/^\[\d/.test(part)) return part;
    return part.match(/\d+/g).map((n) => {
      const source = sources.find((s) => s.number === Number(n));
      return source ? (
        <button key={`${i}-${n}`} className="citation" aria-label={`Show source ${n}`} onClick={() => openSource(source.anchor)}>
          {n}
        </button>
      ) : null;
    });
  });
}

function Reply({ reply, id }) {
  const sources = reply.sources.map((s) => ({ ...s, anchor: `source-${id}-${s.number}` }));
  const cited = sources.filter((s) => s.cited);
  const others = sources.filter((s) => !s.cited);
  return (
    <article className={`reply ${reply.declined ? "declined" : ""}`}>
      <p className="answer">
        <AnswerText text={reply.answer} sources={sources} />
      </p>
      {cited.map((s) => <Source key={s.number} source={s} />)}
      {others.length > 0 && (
        <details className="other-sources">
          <summary>{reply.declined ? "Closest articles found" : "Also retrieved, not cited"}</summary>
          {others.map((s) => <Source key={s.number} source={s} />)}
        </details>
      )}
    </article>
  );
}

export default function App() {
  const [turns, setTurns] = useState([]);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(false);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns.length, loading]);

  async function ask(text) {
    const question = text.trim();
    if (!question || loading) return;
    const id = crypto.randomUUID();
    setDraft("");
    setLoading(true);
    setTurns((all) => [...all, { id, question }]);
    let result;
    try {
      result = { reply: await askQuestion(question) };
    } catch (error) {
      result = { error: error.message };
    }
    setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...result } : t)));
    setLoading(false);
  }

  return (
    <div className="app">
      <header>
        <h1>QuickBite support</h1>
        <p>
          This chatbot uses retrieval-augmented generation (RAG): it finds the relevant QuickBite help articles, answers
          from them and shows its sources. QuickBite is a demo, so it can't see or change real orders.
        </p>
      </header>

      <main aria-live="polite">
        {turns.length === 0 && (
          <div className="examples">
            {EXAMPLES.map((q) => <button key={q} onClick={() => ask(q)}>{q}</button>)}
          </div>
        )}
        {turns.map((t) => (
          <section key={t.id}>
            <p className="question">{t.question}</p>
            {t.reply && <Reply reply={t.reply} id={t.id} />}
            {t.error && <p className="error" role="alert">{t.error}</p>}
          </section>
        ))}
        {loading && <p className="loading">Checking the help articles...</p>}
        <div ref={endRef} />
      </main>

      <form onSubmit={(e) => { e.preventDefault(); ask(draft); }}>
        <input
          aria-label="Your question"
          placeholder="Ask about an order, refund or delivery"
          value={draft}
          maxLength={1000}
          onChange={(e) => setDraft(e.target.value)}
        />
        <button type="submit" disabled={loading || !draft.trim()}>Ask</button>
      </form>
    </div>
  );
}
