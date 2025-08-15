// src/App.js
import React, { useState } from "react";
import PdfViewer from "./PdfViewer";

function App() {
  const [pdfFile, setPdfFile] = useState(null);
  const [pdfId, setPdfId] = useState("");
  const [extractedText, setExtractedText] = useState("");
  const [matches, setMatches] = useState([]);
  const [insights, setInsights] = useState("");
  const [audioUrl, setAudioUrl] = useState("");

  async function uploadFile(file) {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/upload", { method: "POST", body: fd });
    const data = await res.json();
    setPdfId(data.pdf_id);
    alert("Uploaded — pdf_id: " + data.pdf_id);
  }

  async function requestMatches(extracted_text) {
    setExtractedText(extracted_text);
    const res = await fetch("/match_region", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ extracted_text, top_k: 10 }),
    });
    const data = await res.json();
    setMatches(data.matches || []);
  }

  async function requestInsights() {
    const res = await fetch("/generate_insights", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ matches }),
    });
    const data = await res.json();
    setInsights(data.insights);
  }

  async function requestAudio() {
    if (!insights) {
      alert("Generate insights first");
      return;
    }
    const res = await fetch("/generate_audio", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ insights_text: insights }),
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    setAudioUrl(url);
  }

  return (
    <div style={{ padding: 20 }}>
      <h1>PDF FAISS — Demo</h1>

      <section style={{ marginBottom: 16 }}>
        <input
          type="file"
          accept="application/pdf"
          onChange={(e) => {
            setPdfFile(e.target.files[0]);
          }}
        />
        <button
          onClick={() => {
            if (!pdfFile) return alert("Choose a PDF first");
            uploadFile(pdfFile);
          }}
        >
          Upload PDF
        </button>
        <div>Current pdf_id: <strong>{pdfId}</strong></div>
      </section>

      <section style={{ marginBottom: 20 }}>
        <h3>Viewer & Region Select</h3>
        {!pdfId && <div>Upload a PDF first.</div>}
        {pdfId && (
          <PdfViewer
            pdfId={pdfId}
            pageNo={0}
            onExtracted={(text) => {
              // after region selection, PdfViewer calls this with extracted text
              requestMatches(text);
            }}
          />
        )}
      </section>

      <section style={{ marginBottom: 20 }}>
        <h3>Matches</h3>
        <pre style={{ maxHeight: 180, overflow: "auto", background: "#f8f8f8", padding: 8 }}>
          {JSON.stringify(matches, null, 2)}
        </pre>
        <button onClick={requestInsights} disabled={matches.length === 0}>
          Generate Insights (Gemini)
        </button>
      </section>

      <section style={{ marginBottom: 20 }}>
        <h3>Insights</h3>
        <pre style={{ whiteSpace: "pre-wrap", background: "#f8f8f8", padding: 8 }}>
          {insights}
        </pre>
        <button onClick={requestAudio} disabled={!insights}>
          Generate Audio (pyttsx3)
        </button>
        {audioUrl && <audio controls src={audioUrl} style={{ display: "block", marginTop: 8 }} />}
      </section>
    </div>
  );
}

export default App;
