import { useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export default function App() {
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const check = async () => {
    setError("");
    setResult(null);
    setLoading(true);
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, text }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Something went wrong");
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const clear = () => {
    setTitle("");
    setText("");
    setResult(null);
    setError("");
  };

  return (
    <main className="container">
      <h1>📰 Fake News Detector</h1>
      <p className="sub">
        Paste a news headline and article. A TF-IDF + Logistic Regression model
        predicts whether it reads like real or fake news.
      </p>

      <input
        className="field"
        placeholder="Headline (optional)"
        value={title}
        onChange={(e) => setTitle(e.target.value)}
      />
      <textarea
        className="field"
        rows={9}
        placeholder="Paste the article text here (at least 20 words)..."
        value={text}
        onChange={(e) => setText(e.target.value)}
      />

      <div className="row">
        <button onClick={check} disabled={loading || !text.trim()}>
          {loading ? "Analyzing..." : "Check News"}
        </button>
        <button className="ghost" onClick={clear}>
          Clear
        </button>
      </div>

      {error && <div className="card error">{error}</div>}

      {result && (
        <div className={`card ${result.label === "Real" ? "real" : "fake"}`}>
          <h2>{result.label === "Real" ? "✅ Looks Real" : "🚨 Looks Fake"}</h2>
          <div className="bar">
            <div style={{ width: `${result.confidence}%` }} />
          </div>
          <p>Confidence: {result.confidence}%</p>
        </div>
      )}

      <p className="note">
        This model detects writing patterns from its training data. It does not
        verify facts, so always check a trusted source.
      </p>
    </main>
  );
}
