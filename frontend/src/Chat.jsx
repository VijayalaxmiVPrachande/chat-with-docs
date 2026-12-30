import { useState, useRef, useEffect } from "react";
import { askQuestion } from "./api";

function Chat({ doc, onReset }) {
    const [messages, setMessages] = useState([]);
    const [input, setInput] = useState("");
    const [loading, setLoading] = useState(false);
    const bottomRef = useRef(null);

    useEffect(() => {
        bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }, [messages, loading]);

    const handleSend = async () => {
        const question = input.trim();
        if (!question || loading) return;

        setMessages((prev) => [...prev, { role: "user", text: question }]);
        setInput("");
        setLoading(true);

        try {
            const history = messages
                .filter((m) => m.role !== "error")
                .slice(-6)
                .map((m) => ({ role: m.role, content: m.text }));
            const data = await askQuestion(doc.doc_id, question, history);
            setMessages((prev) => [
                ...prev,
                { role: "assistant", text: data.answer, sources: data.sources },
            ]);
        } catch (err) {
            setMessages((prev) => [...prev, { role: "error", text: err.message }]);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="page">
            <div className="card chat-card">
                <div className="chat-header">
                    <div className="file-info">
                        <span className="file-badge">PDF</span>
                        <span className="file-name">{doc.filename}</span>
                    </div>
                    <button className="ghost" onClick={onReset}>
                        New PDF
                    </button>
                </div>

                <div className="messages">
                    {messages.length === 0 && (
                        <div className="empty">
                            <p className="empty-title">Ask anything about your document</p>
                            <p className="empty-sub">
                                Try "Give me a summary" or a specific question.
                            </p>
                        </div>
                    )}

                    {messages.map((m, i) => (
                        <div key={i} className={`message ${m.role}`}>
                            <p>{m.text}</p>

                            {m.sources && m.sources.length > 0 && (
                                <details className="sources">
                                    <summary>
                                        Retrieved from pages{" "}
                                        {[...new Set(m.sources.map((s) => s.page))]
                                            .sort((a, b) => a - b)
                                            .join(", ")}
                                    </summary>
                                    {m.sources.map((s, j) => (
                                        <div key={j} className="source">
                                            <strong>Page {s.page}</strong>
                                            <pre>{s.snippet}</pre>
                                        </div>
                                    ))}
                                </details>
                            )}
                        </div>
                    ))}

                    {loading && (
                        <div className="message assistant">
                            <span className="typing">
                                <i />
                                <i />
                                <i />
                            </span>
                        </div>
                    )}
                    <div ref={bottomRef} />
                </div>

                <div className="input-row">
                    <input
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        onKeyDown={(e) => e.key === "Enter" && handleSend()}
                        placeholder="Ask a question..."
                        disabled={loading}
                    />
                    <button
                        className="primary"
                        onClick={handleSend}
                        disabled={loading || !input.trim()}
                    >
                        Send
                    </button>
                </div>
            </div>
        </div>
    );
}

export default Chat;