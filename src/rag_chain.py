from typing import List, Dict, Any
# from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document
# from langchain_community.chat_models import ChatOpenAI
from langchain_openai import ChatOpenAI
import asyncio
import logging

from .vector_store import SupportVectorStore
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

openai_api = os.getenv("OPENAI_API_KEY")
logger = logging.getLogger(__name__)


class SupportRAGChain:
    """
    A class implementing the Retrieval-Augmented Generation (RAG) chain for support tickets.
    
    This class combines vector similarity search with LLM-based generation to provide
    relevant and contextual responses to support queries.
    
    IMPORTANT:
    - Empty queries MUST be rejected with the EXACT error message: "Query cannot be empty"
    - Queries shorter than 10 characters MUST be rejected with the EXACT error message: 
      "Query too short. Please provide more details."
    - Context preparation MUST follow the exact format specified in _prepare_context
    """
    
    def __init__(self, vector_store: SupportVectorStore):
        """
        Initialize the RAG chain with a vector store and LLM.
        Make sure the llm should be openAI gpt-4o
        
        Args:
            vector_store (SupportVectorStore): Vector store containing support tickets
        """
        self.vector_store = vector_store
        
       
       
        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0.1,
            openai_api_key=openai_api  
        )
        
       
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful support assistant. Based on the provided support ticket context, 
            provide a clear and helpful response to the user's query. If the context contains relevant information,
            use it to provide specific guidance. If no relevant information is found, provide a general helpful response."""),
            ("human", """Context from similar support tickets:
{context}

User Query: {query}

Please provide a helpful response based on the context above:""")
        ])
        
        logger.info("Initialized SupportRAGChain with vector store and GPT-4o")

        

    def get_relevant_documents(
        self, 
        query: str, 
        support_type: str = None, 
        k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant support tickets for a given query.
        
        IMPORTANT:
        - Empty queries or queries shorter than 10 characters MUST be rejected with ValueError
        - The exact error message should be: "Query too short. Please provide more details."
        
        Args:
            query (str): User's support query
            support_type (str, optional): Specific support type to search for
            k (int): Number of documents to retrieve
            
        Returns:
            List[Dict[str, Any]]: List of relevant documents with metadata
            
        Raises:
            ValueError: If query is empty or too short (less than 10 characters)
        """
       
        if not query or len(query.strip()) < 10:
            raise ValueError("Query too short. Please provide more details.")
        
       
        return self.vector_store.query_similar(query, support_type, k)



    def _prepare_context(self, documents: List[Dict[str, Any]]) -> str:
        """
        Prepare retrieved documents into a formatted context string.
        
        IMPORTANT:
        - The context MUST be formatted with the EXACT format shown below
        - Each document must include: Support Type, Tags, and Content
        - When no documents are found, return "No relevant support tickets found."
        
        Args:
            documents (List[Dict[str, Any]]): Retrieved similar documents
            
        Returns:
            str: Formatted context string with the exact format:
            
            Ticket {i}:
            Support Type: {doc['metadata'].get('support_type', 'Unknown')}
            Tags: {', '.join(doc['metadata'].get('tags', []))}
            Content: {doc['content']}
        """
        if not documents:
            return "No relevant support tickets found."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            support_type = doc['metadata'].get('support_type', 'Unknown')
            tags = ', '.join(doc['metadata'].get('tags', []))
            content = doc['content']
            
            ticket_context = f"""Ticket {i}:
Support Type: {support_type}
Tags: {tags}
Content: {content}"""
            
            context_parts.append(ticket_context)
        
        return '\n\n'.join(context_parts)

    async def query(
        self, 
        query: str, 
        support_type: str = None
    ) -> str:
        """
        Generate a response to a support query using RAG.
        
        IMPORTANT:
        - Empty queries MUST be rejected with the EXACT error message: "Query cannot be empty"
        - Queries with only whitespace MUST be rejected with the EXACT error message: "Query cannot be empty"
        - Queries shorter than 10 characters MUST be rejected with the EXACT error message:
          "Query too short. Please provide more details."
        
        Args:
            query (str): User's support query
            support_type (str, optional): Specific support type to search for
            
        Returns:
            str: Generated response based on relevant support tickets
            
        Raises:
            ValueError: With message "Query cannot be empty" if query is empty or whitespace only
            ValueError: With message "Query too short. Please provide more details." if query is shorter than 10 chars
            Exception: If there's an error generating the response
        """
       
        if not query:
            raise ValueError("Query cannot be empty")
        
       
        if query.strip() == "":
            raise ValueError("Query cannot be empty")
        
       
        if len(query.strip()) < 10:
            raise ValueError("Query too short. Please provide more details.")
        
        try:
           
            relevant_docs = self.get_relevant_documents(query, support_type)
            
            
            context = self._prepare_context(relevant_docs)
            
           
            messages = self.prompt_template.format_messages(
                context=context,
                query=query
            )
            
           
            response = await self.llm.ainvoke(messages)
            
            return response.content
            
        except ValueError:
          
            raise
        except Exception as e:
            logger.error(f"Error generating RAG response: {e}")
            raise Exception(f"Error generating response: {str(e)}")
