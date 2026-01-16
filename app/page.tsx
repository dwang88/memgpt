"use client";
import { useState } from 'react';

export default function ChatPage() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<{role: string, content: string, tools?: string[]}[]>([]);
  const [loading, setLoading] = useState(false);

  const sendMessage = async () => {
    if (!input) return;
    
    const newMessages = [...messages, { role: 'user', content: input }];
    setMessages(newMessages);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch("http://localhost:8000/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: input }),
      });
      const data = await res.json();
      setMessages([...newMessages, { role: 'assistant', content: data.response, tools: data.tools }]);
    } catch (error) {
      console.error("Error sending message:", error);
      setMessages([...newMessages, { role: 'assistant', content: "Error: Failed to send message." }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ margin: '20px'}}>      
      <div style={{ marginBottom: '20px'}}>
        {messages.map((m, i) => (
          <div key={i} style={{ margin: '10px 0' }}>
            <strong>{m.role.toUpperCase()}:</strong> {m.content}
            {m.tools && m.tools.length > 0 && (
              <div style={{ fontSize: '0.8em', color: '#666', marginTop: '5px' }}>
                Tools used: {m.tools.join(", ")}
              </div>
            )}
          </div>
        ))}
        {loading && <div>MemGPT is thinking...</div>}
      </div>

      <div>
        <input 
          value={input} 
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && sendMessage()}
          placeholder="Type a message..."
          style={{ marginRight: '10px' }}
        />
        <button onClick={sendMessage}>Send</button>
      </div>
    </div>
  );
}
