import json
import pickle
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import os
from sentence_transformers import SentenceTransformer
import faiss
import hashlib

class RAGEngine:
    """RAG engine for storing and retrieving similar CI/CD failure patterns"""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.encoder = SentenceTransformer(model_name)
        self.index = None
        self.knowledge_base = []
        self.embeddings_dim = 384  # Dimension for MiniLM model
        self.index_path = "./models/rag_index.faiss"
        self.kb_path = "./models/knowledge_base.pkl"
        
        # Create models directory if it doesn't exist
        os.makedirs("./models", exist_ok=True)
        
        # Load existing index if available
        self.load_index()
    
    def train_on_logs(self, log_entries: List[Dict]) -> Dict:
        """Train the RAG model on historical log data"""
        
        print("\n🎓 Training RAG Model on Historical Logs...")
        print("-" * 50)
        
        successful_entries = 0
        
        for i, entry in enumerate(log_entries):
            try:
                # Extract key information
                root_cause = entry.get('root_cause', '')
                error_pattern = entry.get('error_pattern', '')
                solution = entry.get('solution', {})
                tools_used = entry.get('tools_used', [])
                
                # Create a searchable text representation
                text = f"Root Cause: {root_cause}\nError: {error_pattern}"
                
                # Generate embedding
                embedding = self.encoder.encode([text])[0]
                
                # Add to knowledge base
                kb_entry = {
                    'id': hashlib.md5(text.encode()).hexdigest(),
                    'text': text,
                    'root_cause': root_cause,
                    'error_pattern': error_pattern,
                    'solution': solution,
                    'tools_used': tools_used,
                    'success_rate': entry.get('success_rate', 0),
                    'timestamp': entry.get('timestamp', datetime.now().isoformat()),
                    'source': entry.get('source', 'training')
                }
                
                self.knowledge_base.append(kb_entry)
                
                # Add to FAISS index
                if self.index is None:
                    self.index = faiss.IndexFlatL2(self.embeddings_dim)
                
                self.index.add(np.array([embedding], dtype=np.float32))
                successful_entries += 1
                
                if (i + 1) % 10 == 0:
                    print(f"  Processed {i + 1}/{len(log_entries)} entries...")
                    
            except Exception as e:
                print(f"  ⚠️ Error processing entry {i}: {str(e)}")
        
        # Save the trained model
        self.save_index()
        
        print(f"\n✅ Training complete! Processed {successful_entries}/{len(log_entries)} entries")
        print(f"📊 Knowledge base now contains {len(self.knowledge_base)} patterns")
        
        return {
            'entries_processed': successful_entries,
            'total_entries': len(log_entries),
            'kb_size': len(self.knowledge_base)
        }
    
    def search_similar_issues(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for similar issues in the knowledge base"""
        
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Generate embedding for query
        query_embedding = self.encoder.encode([query])[0]
        
        # Search in FAISS index
        distances, indices = self.index.search(
            np.array([query_embedding], dtype=np.float32), 
            min(top_k, self.index.ntotal)
        )
        
        # Retrieve matching entries
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.knowledge_base):
                entry = self.knowledge_base[idx].copy()
                entry['similarity_score'] = float(1 / (1 + distances[0][i]))
                results.append(entry)
        
        # Sort by similarity score
        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        return results
    
    def add_new_solution(self, root_cause: str, error_pattern: str, 
                        solution: Dict, tools_used: List[str], 
                        success: bool = True):
        """Add a new solution to the knowledge base"""
        
        text = f"Root Cause: {root_cause}\nError: {error_pattern}"
        embedding = self.encoder.encode([text])[0]
        
        kb_entry = {
            'id': hashlib.md5(text.encode()).hexdigest(),
            'text': text,
            'root_cause': root_cause,
            'error_pattern': error_pattern,
            'solution': solution,
            'tools_used': tools_used,
            'success_rate': 100 if success else 0,
            'timestamp': datetime.now().isoformat(),
            'source': 'user_feedback'
        }
        
        self.knowledge_base.append(kb_entry)
        
        if self.index is None:
            self.index = faiss.IndexFlatL2(self.embeddings_dim)
        
        self.index.add(np.array([embedding], dtype=np.float32))
        
        # Save updated index
        self.save_index()
        
        print(f"✅ New solution added to knowledge base")
    
    def save_index(self):
        """Save the FAISS index and knowledge base"""
        
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)
        
        with open(self.kb_path, 'wb') as f:
            pickle.dump(self.knowledge_base, f)
    
    def load_index(self):
        """Load existing FAISS index and knowledge base"""
        
        if os.path.exists(self.index_path) and os.path.exists(self.kb_path):
            try:
                self.index = faiss.read_index(self.index_path)
                with open(self.kb_path, 'rb') as f:
                    self.knowledge_base = pickle.load(f)
                print(f"📚 Loaded existing knowledge base with {len(self.knowledge_base)} entries")
            except Exception as e:
                print(f"⚠️ Could not load existing index: {str(e)}")
                self.index = None
                self.knowledge_base = []