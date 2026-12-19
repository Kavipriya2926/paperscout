import { useState } from "react";
import AskPage from "./components/AskPage";
import ResultsPage from "./components/ResultsPage";

type Tab = "ask" | "results";

export default function App() {
  const [tab, setTab] = useState<Tab>("ask");
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">PaperScout</span>
          <span className="tagline">Agentic search over arXiv, with measured results</span>
        </div>
        <nav>
          <button className={tab === "ask" ? "active" : ""} onClick={() => setTab("ask")}>
            Ask
          </button>
          <button className={tab === "results" ? "active" : ""} onClick={() => setTab("results")}>
            Benchmark
          </button>
        </nav>
      </header>
      <main>{tab === "ask" ? <AskPage /> : <ResultsPage />}</main>
    </div>
  );
}
