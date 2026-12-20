import { useState } from "react";
import { uploadPdf } from "./api";
import "./App.css";
import Chat from "./Chat";

function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [doc, setDoc] = useState(null);

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const data = await uploadPdf(file);
      setDoc(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  if (doc) {
    return (
      <Chat
        doc={doc}
        onReset={() => {
          setDoc(null);
          setFile(null);
        }}
      />
    );
  }

  return (
    <div className="page">
      <div className="card upload-card">
        <div className="logo">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" />
            <path d="M14 3v5h5" />
            <path d="M9 13h6M9 17h4" />
          </svg>
        </div>
        <h1>Chat with your documents</h1>
        <p className="subtitle">
          Upload a PDF and ask questions in plain English. Answers come only
          from your document, with page sources.
        </p>

        <label className="dropzone">
          <input
            type="file"
            accept="application/pdf"
            hidden
            onChange={(e) => setFile(e.target.files[0])}
          />
          <span className="drop-title">
            {file ? file.name : "Click to choose a PDF"}
          </span>
          <span className="drop-sub">
            {file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : "PDF files only"}
          </span>
        </label>

        <button className="primary" onClick={handleUpload} disabled={!file || loading}>
          {loading ? (
            <>
              <span className="spinner" /> Processing PDF...
            </>
          ) : (
            "Upload and start chatting"
          )}
        </button>

        {error && <p className="error">{error}</p>}
      </div>
    </div>
  );
}

export default App;