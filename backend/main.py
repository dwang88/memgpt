from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
import os
import json
import uuid
import hashlib
import csv
from typing import List, Dict, Any, Optional, Tuple
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
try:
    from openai import OpenAI
    import chromadb
    from chromadb.utils import embedding_functions
    from pypdf import PdfReader
except ImportError:
    pass 
from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-5-nano"
CHROMA_PATH = "./chroma_db"

def log_event(event_type: str, message: str):
    print(f"\033[94m[{event_type}]\033[0m {message}")

def approx_tokens(text: Optional[str]) -> int:
    if not text:
        return 0
    return len(text) // 4

class WorkingContext:
    def __init__(self, capacity: int = 30000):
        self.capacity = capacity
        self.notes: List[str] = []

    def append(self, text: str):
        self.notes.append(text)
        log_event("WORKING_CTX", f"Appended: {text[:50]}...")
        while self.token_count() > self.capacity:
            removed = self.notes.pop(0)
            log_event("WORKING_CTX", f"Evicted oldest note: {removed[:30]}...")

    def replace(self, old_text: str, new_text: str):
        for i, note in enumerate(self.notes):
            if old_text in note:
                self.notes[i] = note.replace(old_text, new_text)
                log_event("WORKING_CTX", f"Replaced text in note {i}")
                return
        log_event("WORKING_CTX", f"Replace failed: '{old_text}' not found.")

    def token_count(self) -> int:
        return sum(approx_tokens(n) for n in self.notes)

    def render(self) -> str:
        if not self.notes:
            return "(Empty)"
        return "\n- ".join(self.notes)

class VectorStorage:
    def __init__(self, collection_name: str):
        self.client = chromadb.PersistentClient(path=CHROMA_PATH)
        
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.ef
        )

    def add(self, text: str, metadata: Dict[str, Any] = None):
        if not text.strip():
            return
        doc_id = str(uuid.uuid4())
        self.collection.add(
            documents=[text],
            metadatas=[metadata or {}],
            ids=[doc_id]
        )

    def search(self, query: str, k: int = 5, where: Optional[Dict[str, Any]] = None) -> List[str]:
        results = self.collection.query(
            query_texts=[query],
            n_results=k,
            where=where
        )
        docs = results['documents'][0] if results['documents'] else []
        return docs
    
    def search_exact(self, query: str, limit: int = 5) -> List[str]:
        matches = []
        all_docs = self.collection.get()
        documents = all_docs['documents']
        metadatas = all_docs['metadatas']
        
        query_lower = query.lower()
        
        for doc, meta in zip(documents, metadatas):
            if query_lower in doc.lower():
                matches.append((doc, meta))
                
        return [m[0] for m in matches[:limit]]

    def delete_collection(self):
        try:
            self.client.delete_collection(self.collection.name)
        except:
            pass


@dataclass
class Message:
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[Any]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

class FIFOQueue:
    def __init__(self, recall_storage: VectorStorage, summarizer, max_tokens: int = 300000):
        self.queue = deque()
        self.max_tokens = max_tokens
        self.recall = recall_storage
        self.summarizer = summarizer
        self.summary = "No summary yet."

    def append(self, msg: Message):
        self.queue.append(msg)
        
    def token_count(self) -> int:
        total = approx_tokens(self.summary)
        for m in self.queue:
            if m.content:
                total += approx_tokens(m.content)
            if m.tool_calls:
                total += 100 
        return total

    def evict_if_needed(self):
        evicted_batch = []
        
        while self.token_count() > self.max_tokens and len(self.queue) > 1:
            first_msg = self.queue[0]
            
            if first_msg.role == "tool":
                msg = self.queue.popleft()
                evicted_batch.append(msg)
                
                text_to_store = f"[{msg.role}] {msg.content}"
                self.recall.add(text_to_store, metadata={"role": msg.role, "timestamp": str(datetime.now())})
                log_event("FIFO_EVICT", f"Moved ORPHAN tool to Recall: {text_to_store[:50]}...")
                continue
                
            msg = self.queue.popleft()
            evicted_batch.append(msg)
            
            text_to_store = f"[{msg.role}] {msg.content}"
            if msg.tool_calls:
                text_to_store += f" (Tool Calls: {len(msg.tool_calls)})"
            
            self.recall.add(text_to_store, metadata={"role": msg.role, "timestamp": str(datetime.now())})
            log_event("FIFO_EVICT", f"Moved to Recall: {text_to_store[:50]}")
            
        while self.queue and self.queue[0].role == "tool":
            msg = self.queue.popleft()
            evicted_batch.append(msg)
            
            text_to_store = f"[{msg.role}] {msg.content}"
            self.recall.add(text_to_store, metadata={"role": msg.role, "timestamp": str(datetime.now())})
            
            log_event("FIFO_EVICT", "Removing orphaned tool message from start of queue.")

        if evicted_batch:
            log_event("FIFO_EVICT", f"Summarizing {len(evicted_batch)} evicted messages...")
            self.summary = self.summarizer(self.summary, evicted_batch)

    def render(self) -> List[Dict[str, Any]]:
        output = []
        for m in self.queue:
            d = {"role": m.role}
            if m.content is not None:
                d["content"] = m.content
            if m.tool_calls:
                d["tool_calls"] = m.tool_calls
            if m.tool_call_id:
                d["tool_call_id"] = m.tool_call_id
            if m.name:
                d["name"] = m.name
            output.append(d)
        return output

class MemGPTAgent:
    def __init__(self):
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = MODEL_NAME
        
        self.working_context = WorkingContext()
        self.recall_storage = VectorStorage("recall_memory")
        self.archival_storage = VectorStorage("archival_memory")
        
        self.queue = FIFOQueue(self.recall_storage, self._summarize_history)
        
        self.system_prompt_base = (
            "You are MemGPT, an LLM with an Operating System managing your memory.\n"
            "You have access to:\n"
            "1. Working Context (RAM): active notes you can read/write.\n"
            "2. Recall Storage (History): your past conversation log (vector db).\n"
            "3. Archival Storage (Disk): uploaded documents/files (vector db).\n"
            "4. CSV Files (Direct): read and filter CSV files on disk.\n\n"
            "RULES:\n"
            "- If you learn something important, call `working_context_append`.\n"
            "- If you need to remember past events, call `recall_storage_search`.\n"
            "- For STRUCTURED DATA (CSV files), ALWAYS use `read_csv_file` with filters FIRST.\n"
            "- For UNSTRUCTURED DATA (PDFs, text docs), use `archival_storage_search`.\n"
            "- CRITICAL: When user asks for data from CSVs (e.g., transactions by date), use `read_csv_file` with appropriate filters.\n"
            "- CRITICAL: Archival Storage may ALREADY contain data. ALWAYS search it before asking the user for files.\n"
            "- CRITICAL: When performing complex tasks (e.g., cross-referencing CSV vs PDF), DO NOT ask the user to do it. You must:\n"
            "  1. Search for the first data set (e.g., 'CSV transactions January 2025').\n"
            "  2. Parse the results. If some data is missing (e.g., specific transaction IDs), perform a SECOND search for that specific data (e.g., 'TransactionID TX12345 details').\n"
            "  3. Repeat until you have all facts, THEN output the final answer.\n"
            "- CRITICAL: When stating facts, you MUST cite your source using the provided metadata (Source, Page, Row, etc.). Compliance requires provenance.\n"
            "- If you feel 'memory pressure' (context getting full), summarize info into Working Context.\n"
            "- Always use tools to manage your state. Do not rely on implicit context alone.\n"
        )

    def _summarize_history(self, current_summary: str, evicted_messages: List[Message]) -> str:
        if not evicted_messages:
            return current_summary
        
        transcript = ""
        for m in evicted_messages:
            content = m.content if m.content else ""
            if m.tool_calls:
                content += f" (Tool Calls: {len(m.tool_calls)})"
            transcript += f"[{m.role}]: {content}\n"

        prompt = (
            "You are a memory manager for an AI. "
            "Update the recursive summary of the conversation history.\n\n"
            "EXISTING SUMMARY:\n"
            f"{current_summary}\n\n"
            "NEWLY EVICTED MESSAGES (to be merged into summary):\n"
            f"{transcript}\n\n"
            "INSTRUCTIONS:\n"
            "1. Incorporate key facts, decisions, and outcomes from the evicted messages into the summary.\n"
            "2. Keep the summary concise but comprehensive enough to maintain continuity.\n"
            "3. Do not lose track of long-term goals or critical errors.\n"
            "4. The summary will be shown to the AI as 'PRIOR CONVERSATION SUMMARY'. Write it as a narrative log of what happened.\n"
            "5. Output ONLY the updated summary."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": prompt}]
            )
            return response.choices[0].message.content
        except Exception as e:
            log_event("SUMMARY_ERROR", f"Failed to summarize: {e}")
            return current_summary

    def _get_system_message(self) -> Dict[str, str]:
        current_context = self.working_context.render()
        
        q_usage = self.queue.token_count()
        q_limit = self.queue.max_tokens
        q_pct = min(100, int((q_usage / q_limit) * 100))
        
        w_usage = self.working_context.token_count()
        w_limit = self.working_context.capacity
        w_pct = min(100, int((w_usage / w_limit) * 100))
        
        memory_status = (
            "MEMORY STATUS:\n"
            f"- FIFO Queue: {q_pct}% ({q_usage}/{q_limit} tokens)\n"
            f"- Working Context: {w_pct}% ({w_usage}/{w_limit} tokens)\n"
        )
        
        if q_pct >= 70:
            memory_status += "⚠️ WARNING: FIFO Queue pressure! Eviction imminent. Summarize important history.\n"
        if w_pct >= 80:
            memory_status += "⚠️ WARNING: Working Context high! Consolidate notes.\n"

        prompt = (
            f"{self.system_prompt_base}\n\n"
            f"{memory_status}\n\n"
            f"CURRENT WORKING CONTEXT:\n{current_context}"
        )
        
        if self.queue.summary:
            prompt += f"\n\nPRIOR CONVERSATION SUMMARY:\n{self.queue.summary}"
        return {"role": "system", "content": prompt}

    def _get_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "working_context_append",
                    "description": "Append a note to your working memory (RAM). Use this for facts, users' names, or current tasks.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "The text to remember"}
                        },
                        "required": ["text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "working_context_replace",
                    "description": "Replace an old note with a new one in working memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "old_text": {"type": "string", "description": "Text to find"},
                            "new_text": {"type": "string", "description": "Text to replace it with"}
                        },
                        "required": ["old_text", "new_text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "recall_storage_search",
                    "description": "Search your conversation history (episodic memory). Use this to remember past events or what the user said.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Semantic query"},
                            "role": {"type": "string", "description": "Filter by role: 'user', 'assistant', 'system', or 'tool'."}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "archival_storage_search",
                    "description": "Search uploaded documents/files (factual memory). Use this to look up static facts.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Semantic query"},
                            "filename": {"type": "string", "description": "Filter by specific filename (e.g. 'transactions.csv')"},
                            "limit": {"type": "integer", "description": "Number of results to return (default 10, max 100). Use higher limit as needed."}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "archival_storage_grep",
                    "description": "Exact keyword/substring match in archival storage. Returns CHUNKS containing the match; YOU must filter the specific lines.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Exact string to find (e.g. '107017' or 'TX07992')"},
                            "limit": {"type": "integer", "description": "Number of results to return (default 50, max 1000)."}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_csv_file",
                    "description": "Read and filter CSV files directly from disk. Use this for structured data queries (e.g., finding transactions by date, account, etc.). Much faster and more accurate than semantic search for CSV data.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string", "description": "CSV filename (e.g., 'transactions.csv')"},
                            "filters": {
                                "type": "object",
                                "description": "Column-value pairs to filter rows (e.g., {'Date': '2025-01-24', 'Department': 'Finance'}). All filters must match (AND logic).",
                                "additionalProperties": {"type": "string"}
                            },
                            "limit": {"type": "integer", "description": "Maximum number of rows to return (default 10, max 1000)"}
                        },
                        "required": ["filename"]
                    }
                }
            }
        ]

    async def execute_tool(self, tool_call) -> str:
        name = tool_call.function.name
        try:
            args = json.loads(tool_call.function.arguments)
        except:
            return "Error: Invalid JSON arguments."

        log_event("SYSCALL", f"Executing {name}({args})")

        if name == "working_context_append":
            self.working_context.append(args["text"])
            return "Success: Note appended."
        
        elif name == "working_context_replace":
            self.working_context.replace(args["old_text"], args["new_text"])
            return "Success: Note replaced (if found)."
        
        elif name == "recall_storage_search":
            query = args["query"]
            role = args.get("role")
            where_filter = {"role": role} if role else None
            
            results = self.recall_storage.search(query, k=5, where=where_filter)
            return f"Recall Results (Episodic):\n{json.dumps(results, indent=2)}"
        
        elif name == "archival_storage_search":
            query = args["query"]
            limit = args.get("limit", 10)
            filename = args.get("filename")
            
            limit = min(limit, 100)
            
            where_filter = {"source": filename} if filename else None
            
            results = self.archival_storage.search(query, k=limit, where=where_filter)
            return f"Archival Results (Factual):\n{json.dumps(results, indent=2)}"
        
        elif name == "archival_storage_grep":
            query = args["query"]
            limit = args.get("limit", 50)
            
            limit = min(limit, 1000)
            
            results = self.archival_storage.search_exact(query, limit=limit)
            return f"Grep Results (Exact Match):\n{json.dumps(results, indent=2)}"
        
        elif name == "read_csv_file":
            filename = args["filename"]
            filters = args.get("filters", {})
            limit = args.get("limit", 10)
            limit = min(limit, 1000)
            
            if not os.path.exists(filename):
                return f"Error: File '{filename}' not found."
            
            try:
                matching_rows = []
                with open(filename, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    headers = reader.fieldnames
                    
                    for row in reader:
                        if filters:
                            match = all(
                                row.get(col, "").strip() == val.strip()
                                for col, val in filters.items()
                            )
                            if not match:
                                continue
                        
                        matching_rows.append(row)
                        
                        if len(matching_rows) >= limit:
                            break
                
                result = {
                    "filename": filename,
                    "headers": headers,
                    "filters_applied": filters,
                    "rows_found": len(matching_rows),
                    "rows": matching_rows
                }
                
                return f"CSV Read Results:\n{json.dumps(result, indent=2)}"
            
            except Exception as e:
                return f"Error reading CSV: {str(e)}"
        
        else:
            return f"Error: Unknown tool {name}"

    async def step(self, user_input: Optional[str] = None):
        tool_logs = []
        if user_input:
            self.queue.append(Message(role="user", content=user_input))
            self.recall_storage.add(f"[User] {user_input}", metadata={"role": "user"})

        while True:
            self.queue.evict_if_needed()

            messages = [self._get_system_message()] + self.queue.render()

            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self._get_tools(),
                    tool_choice="auto"
                )
            except Exception as e:
                return f"LLM Error: {e}", tool_logs

            msg = response.choices[0].message
            self.queue.append(Message(
                role=msg.role, 
                content=msg.content, 
                tool_calls=msg.tool_calls
            ))

            if msg.tool_calls:
                for tc in msg.tool_calls:
                    result = await self.execute_tool(tc)
                    tool_logs.append(f"Used tool: {tc.function.name}")
                    self.queue.append(Message(
                        role="tool",
                        tool_call_id=tc.id,
                        name=tc.function.name,
                        content=result
                    ))
                continue
            
            if msg.content:
                self.recall_storage.add(f"[Assistant] {msg.content}", metadata={"role": "assistant"})
                return msg.content, tool_logs
            
            return "(No response generated)", tool_logs

    async def ingest_file(self, filename: str, content: str, page: Optional[int] = None):
        log_event("INGEST", f"Processing {filename}..." + (f" (Page {page})" if page else ""))
        
        if filename.lower().endswith(".csv"):
            lines = content.splitlines()
            if not lines:
                return
            
            header = lines[0]
            lines_per_chunk = 10
            
            for i in range(1, len(lines), lines_per_chunk):
                chunk_lines = lines[i : i + lines_per_chunk]
                chunk_text = f"File: {filename}\nHeaders: {header}\n" + "\n".join(chunk_lines)
                
                chunk_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
                
                meta = {
                    "source": filename,
                    "row_range": f"{i}-{i+len(chunk_lines)-1}",
                    "hash": chunk_hash
                }
                self.archival_storage.add(chunk_text, metadata=meta)
                
        else:
            chunk_size = 500
            overlap = 50
            for i in range(0, len(content), chunk_size - overlap):
                chunk = content[i : i + chunk_size]
                
                chunk_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
                
                meta = {
                    "source": filename,
                    "offset": i,
                    "hash": chunk_hash
                }
                if page is not None:
                    meta["page"] = page
                    
                self.archival_storage.add(chunk, metadata=meta)

async def main():
    agent = MemGPTAgent()
    print("=== MemGPT v2 (ChromaDB + Function Calling) Initialized ===")
    print("Type '/upload' to ingest files, or start chatting.")
    
    while True:
        try:
            user_input = input("\nUser: ").strip()
        except EOFError:
            break

        if not user_input:
            continue
            
        if user_input.lower() in ["exit", "quit"]:
            break

        if user_input.lower() == "/upload":
            print("Clearing old archival storage...")
            
            if os.path.exists("transactions.csv"):
                with open("transactions.csv", "r") as f:
                    csv_data = f.read()
                await agent.ingest_file("transactions.csv", csv_data)
            
            pdf_dir = "pdfs"
            if os.path.exists(pdf_dir):
                for fname in os.listdir(pdf_dir):
                    if fname.lower().endswith(".pdf"):
                        path = os.path.join(pdf_dir, fname)
                        try:
                            reader = PdfReader(path)
                            for i, page in enumerate(reader.pages):
                                text = page.extract_text()
                                if text.strip():
                                    await agent.ingest_file(fname, text, page=i+1)
                        except Exception as e:
                            print(f"Error reading {fname}: {e}")
            print("Upload complete.")
            continue

        response, tools = await agent.step(user_input)
        if tools:
            print(f"\n[Tools Used: {', '.join(tools)}]")
        print(f"\nMemGPT: {response}")


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

agent = MemGPTAgent()

@app.post("/chat")
async def chat(request: ChatRequest):
    try: 
        response, tools = await agent.step(request.message)
        return {"response": response, "tools": tools}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
