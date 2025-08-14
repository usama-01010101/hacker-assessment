from typing import List, Dict, Any
import os
import chromadb
from chromadb.config import Settings, DEFAULT_TENANT
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
import logging
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

openai_api = os.getenv("OPENAI_API_KEY")

logger = logging.getLogger(__name__)

class SupportVectorStore:
    """
    A class to manage the vector store for support tickets using ChromaDB.
    
    This class handles the creation, storage, and retrieval of vector embeddings
    for technical, product, and customer support tickets in separate collections.
    
    IMPORTANT:
    - Empty queries (null or whitespace-only) must be rejected with an empty result list
    - Queries shorter than 10 characters must be rejected with an empty result list
    - All metadata must be properly processed for ChromaDB compatibility
    - Embedding model to be used should be OpenAI text-embedding-ada-002
    """
    
    def __init__(self, vecstore_path):
        """Initialize the vector store with ChromaDB client and OpenAI embeddings."""
        
        self.vecstore_path = vecstore_path
        
       
        self.client = chromadb.PersistentClient(
            path=vecstore_path,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-ada-002",
            openai_api_key=openai_api 
        )
        
        logger.info(f"Initialized SupportVectorStore with path: {vecstore_path}")


    def _prepare_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prepare metadata for ChromaDB by converting lists to strings and ensuring valid types.
        
        ChromaDB requires all metadata values to be primitive types (str, int, float, bool).
        Lists must be converted to comma-separated strings, and None values must be handled appropriately.
        
        Args:
            metadata (Dict[str, Any]): Original metadata dictionary
            
        Returns:
            Dict[str, Any]: Processed metadata with ChromaDB-compatible types
        """
        processed_metadata = {}
        
        for key, value in metadata.items():
            if value is None:
                processed_metadata[key] = ""
            elif isinstance(value, list):
               
                processed_metadata[key] = ", ".join(str(item) for item in value)
            else:
              
                processed_metadata[key] = str(value)
        
        return processed_metadata



    def _process_metadata_for_return(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process metadata when retrieving from ChromaDB, converting string-lists back to actual lists.
        
        This function reverses the transformations done in _prepare_metadata() to ensure
        that metadata is returned in the expected format.
        
        Args:
            metadata (Dict[str, Any]): Metadata from ChromaDB
            
        Returns:
            Dict[str, Any]: Processed metadata with proper types
        """
        processed_metadata = metadata.copy()
        
       
        if 'tags' in processed_metadata and isinstance(processed_metadata['tags'], str):
            tags_str = processed_metadata['tags']
            if tags_str.strip():
                processed_metadata['tags'] = [tag.strip() for tag in tags_str.split(',') if tag.strip()]
            else:
                processed_metadata['tags'] = []
        
        return processed_metadata



    def create_vector_store(self, documents_by_type: Dict[str, List[Document]]) -> None:
        """
        Create vector store collections from documents, organized by support type.
        
        Args:
            documents_by_type (Dict[str, List[Document]]): Dictionary of documents organized by support type
        """
        for support_type, documents in documents_by_type.items():
            if not documents:
                logger.info(f"No documents found for support type: {support_type}")
                continue
            
           
            collection_name = f"support_{support_type}"
            
            try:
                
                try:
                    self.client.delete_collection(name=collection_name)
                    logger.info(f"Deleted existing collection: {collection_name}")
                except:
                    pass 
                
               
                collection = self.client.create_collection(
                    name=collection_name,
                    metadata={"support_type": support_type}
                )
                
               
                texts = []
                metadatas = []
                ids = []
                
                for doc in documents:
                    texts.append(doc.page_content)
                    prepared_metadata = self._prepare_metadata(doc.metadata)
                    metadatas.append(prepared_metadata)
                    ids.append(doc.metadata.get('ticket_id', str(len(ids))))
                
               
                embeddings = self.embeddings.embed_documents(texts)
                
                collection.add(
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                    ids=ids
                )
                
                logger.info(f"Created collection '{collection_name}' with {len(documents)} documents")
                
            except Exception as e:
                logger.error(f"Error creating collection for {support_type}: {e}")
                raise


    @classmethod
    def load_local(cls, directory: str) -> 'SupportVectorStore':
        """
        Load a vector store from local storage.
        
        Args:
            directory (str): Directory path containing the vector store
            
        Returns:
            SupportVectorStore: Loaded vector store instance
        """
       
        instance = cls(directory)
        
        
        try:
            collections = instance.client.list_collections()
            collection_names = [col.name for col in collections]
            logger.info(f"Loaded vector store from {directory} with collections: {collection_names}")
        except Exception as e:
            logger.warning(f"Error listing collections from {directory}: {e}")
        
        return instance

    def query_similar(
        self, 
        query: str, 
        support_type: str = None, 
        k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Query the vector store for similar documents.
        
        IMPORTANT:
        - Empty queries (null or whitespace-only) MUST return an empty list
        - When the query is null or whitespace-only, log a warning but DO NOT raise an exception
        - Non-existent support types MUST return an empty list with an appropriate warning
        
        Args:
            query (str): Query text to find similar documents
            support_type (str, optional): Specific support type to query. If None, queries all types
            k (int): Number of similar documents to return per collection
            
        Returns:
            List[Dict[str, Any]]: List of similar documents with their metadata, each containing:
            - 'content': Document content
            - 'metadata': Document metadata
            - 'similarity': Similarity score (1 - distance)
        """
       
        if not query or not query.strip():
            logger.warning("Empty query provided to query_similar")
            return []
        
        results = []
        
       
        if support_type:
            collection_names = [f"support_{support_type}"]
        else:
           
            available_types = self.get_support_types()
            collection_names = [f"support_{stype}" for stype in available_types]
        
       
        try:
            query_embedding = self.embeddings.embed_query(query)
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}")
            return []
        
        for collection_name in collection_names:
            try:
               
                collection = self.client.get_collection(name=collection_name)
                
               
                query_results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=k
                )
                
                
                if query_results and query_results['documents'] and query_results['documents'][0]:
                    documents = query_results['documents'][0]
                    metadatas = query_results['metadatas'][0]
                    distances = query_results['distances'][0]
                    
                    for doc, metadata, distance in zip(documents, metadatas, distances):
                        
                        similarity = 1 - distance
                        
                       
                        processed_metadata = self._process_metadata_for_return(metadata)
                        
                        result = {
                            'content': doc,
                            'metadata': processed_metadata,
                            'similarity': similarity
                        }
                        results.append(result)
                        
            except Exception as e:
                if support_type:
                    logger.warning(f"Support type '{support_type}' not found")
                else:
                    logger.warning(f"Error querying collection {collection_name}: {e}")
        

        results.sort(key=lambda x: x['similarity'], reverse=True)
        
        return results


    def get_support_types(self) -> List[str]:
        """
        Get list of available support types in the vector store.
        
        Returns:
            List[str]: List of support type names
        """
        try:
            collections = self.client.list_collections()
            support_types = []
            
            for collection in collections:
               
                if collection.name.startswith('support_'):
                    support_type = collection.name.replace('support_', '')
                    support_types.append(support_type)
            
            return support_types
            
        except Exception as e:
            logger.error(f"Error getting support types: {e}")
            return []
