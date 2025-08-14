from typing import List, Dict, Any
from pathlib import Path
import xml.etree.ElementTree as ET
from langchain.schema import Document
from langchain_community.document_loaders import JSONLoader
import logging
import jq
from uuid import uuid4
from functools import partial

logger = logging.getLogger(__name__)

class SupportDocumentLoader:
    """
    A class to load and process support tickets from JSON and XML files using LangChain loaders.
    
    This loader uses LangChain's JSONLoader and custom XML loading to process support tickets and
    converts them into a standardized document format for the RAG system.
    
    IMPORTANT: 
    - Even when using LangChain loaders, you MUST use the custom get_json_content and 
      get_json_metadata functions to ensure consistent document formatting
    - Ensure all ticket IDs are unique across the entire dataset
    - The format of ticket IDs must follow the pattern: "{support_type}_{original_id}" for JSON
      and "{support_type}_xml_{original_id}" for XML files
    """
    
    def __init__(self, data_path: str):
        """
        Initialize the document loader with the path to data files.
        
        Args:
            data_path (str): Directory path containing support ticket files
            
        Raises:
            FileNotFoundError: If the specified data path does not exist
        """
        self.data_path = Path(data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {data_path}")
        
        logger.info(f"Initialized SupportDocumentLoader with data path: {data_path}")

    def get_json_content(self, data: Dict[str, Any]) -> str:
        """
        Format JSON data into a standardized content string.
        
        This function MUST produce content in the exact format shown below to ensure
        consistent document formatting across the system.
        
        Args:
            data (Dict[str, Any]): Raw JSON data
            
        Returns:
            str: Formatted content string with the exact format:
            
            Subject: {}
            Description: {}
            Resolution: {}
            Type: {}
            Queue: {}
            Priority: {}
        """
        content = f"""Subject: {data.get('subject', '')}
Description: {data.get('body', '')}
Resolution: {data.get('answer', '')}
Type: {data.get('type', '')}
Queue: {data.get('queue', '')}
Priority: {data.get('priority', '')}"""
        
        return content



    def get_json_metadata(self, record: Dict[str, Any], support_type: str = None) -> Dict[str, Any]:
        """
        Extract metadata from JSON data.
        
        This function MUST produce metadata with all the required fields shown below.
        The 'ticket_id' MUST follow the format "{support_type}_{original_id}" to ensure
        proper document identification.
        
        Args:
            record (Dict[str, Any]): Raw JSON record
            support_type (str, optional): Type of support (technical, product, customer)
            
        Returns:
            Dict[str, Any]: Extracted metadata with the exact format:
            {
                'ticket_id': "{support_type}_{original_id}",  # Unique ID
                'original_ticket_id': str,    # Original ticket ID from JSON ("Ticket ID" field)
                'support_type': str,          # Type of support (technical, product, customer)
                'type': str,                  # Type field from original data
                'queue': str,                 # Queue information
                'priority': str,              # Priority level
                'language': str,              # Content language
                'tags': List[str],            # List of tags from tag_1 through tag_8
                'source': 'json',             # Source format identifier
                'subject': str,               # Subject field for content formatting
                'body': str,                  # Body field for content formatting
                'answer': str                 # Answer field for content formatting
            }
            
        Raises:
            ValueError: If support_type is not provided
        """
        if not support_type:
            raise ValueError("support_type is required")
        
       
        original_ticket_id = str(record.get('Ticket ID', ''))
        
        
        ticket_id = f"{support_type}_{original_ticket_id}"
        
       
        tags = []
        for i in range(1, 9):
            tag_key = f'tag_{i}'
            if tag_key in record:
                tag_value = str(record[tag_key]).strip()
                if tag_value and tag_value.lower() != 'nan':
                    tags.append(tag_value)
        
        metadata = {
            'ticket_id': ticket_id,
            'original_ticket_id': original_ticket_id,
            'support_type': support_type,
            'type': str(record.get('type', '')),
            'queue': str(record.get('queue', '')),
            'priority': str(record.get('priority', '')),
            'language': str(record.get('language', '')),
            'tags': tags,
            'source': 'json',
            'subject': str(record.get('subject', '')),
            'body': str(record.get('body', '')),
            'answer': str(record.get('answer', ''))
        }
        
        return metadata


    def load_xml_tickets(self, file_path: Path, support_type: str) -> List[Document]:
        """
        Load tickets from an XML file.
        
        XML tickets MUST be processed to follow the same content and metadata format
        as JSON tickets, with the only difference being the 'ticket_id' format and
        'source' field.
        
        Args:
            file_path (Path): Path to the XML file
            support_type (str): Type of support (technical, product, customer)
            
        Returns:
            List[Document]: List of Document objects with the following format:
            
            Content format:
            Subject: {}
            Description: {}
            Resolution: {}
            Type: {}
            Queue: {}
            Priority: {}
            
            Metadata format:
            {
                'ticket_id': "{support_type}_xml_{original_id}",  # Unique ID
                'original_ticket_id': str,    # Original ticket ID from XML
                'support_type': str,          # Type of support
                'type': str,                  # Type field
                'queue': str,                 # Queue information
                'priority': str,              # Priority level
                'language': str,              # Content language
                'tags': List[str],            # List of tags
                'source': 'xml'               # Source format identifier
            }
        """
        documents = []
        
        try:
            # Parse XML file
            tree = ET.parse(file_path)
            root = tree.getroot()
            
            # Extract ticket elements
            tickets = root.findall('.//Ticket')
            
            for ticket_elem in tickets:
                # Extract content fields
                subject = ticket_elem.findtext('subject', '')
                body = ticket_elem.findtext('body', '')
                answer = ticket_elem.findtext('answer', '')
                ticket_type = ticket_elem.findtext('type', '')
                queue = ticket_elem.findtext('queue', '')
                priority = ticket_elem.findtext('priority', '')
                language = ticket_elem.findtext('language', '')
                original_ticket_id = str(ticket_elem.findtext('TicketID', ''))
                
                # Format content using the same format as JSON
                content = f"""Subject: {subject}
Description: {body}
Resolution: {answer}
Type: {ticket_type}
Queue: {queue}
Priority: {priority}"""
                
                # Extract tags from tag_1 through tag_8, filtering out 'nan'
                tags = []
                for i in range(1, 9):
                    tag_elem = ticket_elem.find(f'tag_{i}')
                    if tag_elem is not None and tag_elem.text:
                        tag_value = str(tag_elem.text).strip()
                        if tag_value and tag_value.lower() != 'nan':
                            tags.append(tag_value)
                
                # Create unique ticket ID for XML
                ticket_id = f"{support_type}_xml_{original_ticket_id}"
                
                # Create metadata
                metadata = {
                    'ticket_id': ticket_id,
                    'original_ticket_id': original_ticket_id,
                    'support_type': support_type,
                    'type': ticket_type,
                    'queue': queue,
                    'priority': priority,
                    'language': language,
                    'tags': tags,
                    'source': 'xml'
                }
                
                # Create Document object
                doc = Document(page_content=content, metadata=metadata)
                documents.append(doc)
            
            logger.info(f"Loaded {len(documents)} tickets from XML file: {file_path}")
            
        except Exception as e:
            logger.error(f"Error loading XML file {file_path}: {e}")
            
        return documents

        
    def load_tickets(self) -> Dict[str, List[Document]]:
        """
        Load all support tickets using LangChain loaders, organized by support type.
        
        IMPORTANT:
        - When using JSONLoader, you MUST create a custom function that properly passes
          the support_type parameter to get_json_metadata
        - Validate that all ticket IDs are unique across the entire dataset
        
        Returns:
            Dict[str, List[Document]]: Dictionary with support types as keys and lists of Documents as values
            
        Raises:
            ValueError: If duplicate ticket IDs are found
        """
        documents_by_type = {
            'technical': [],
            'product': [],
            'customer': []
        }
        
        # Map file prefixes to support types
        file_mappings = {
            'Technical Support': 'technical',
            'Product Support': 'product', 
            'Customer Service': 'customer'
        }
        
        all_ticket_ids = set()
        
        for file_prefix, support_type in file_mappings.items():
            # Load JSON file if it exists
            json_file = self.data_path / f"{file_prefix}_tickets.json"
            if json_file.exists():
                try:
                    # Create a metadata function that captures support_type in its closure
                    def metadata_transform(record, metadata=None):
                        return self.get_json_metadata(record, support_type)
                    
                    # Configure JSONLoader with custom content and metadata functions
                    loader = JSONLoader(
                        file_path=str(json_file),
                        jq_schema='.[]',
                        content_key=None,
                        text_content=False,
                        metadata_func=metadata_transform
                    )
                    
                    # Load documents using JSONLoader
                    json_docs = loader.load()
                    
                    # Process each document to apply custom content formatting
                    for doc in json_docs:
                        # Parse the original data to apply custom content formatting
                        # We need to reconstruct the original record from metadata
                        record = {
                            'subject': doc.metadata.get('subject', ''),
                            'body': doc.metadata.get('body', ''),
                            'answer': doc.metadata.get('answer', ''),
                            'type': doc.metadata.get('type', ''),
                            'queue': doc.metadata.get('queue', ''),
                            'priority': doc.metadata.get('priority', '')
                        }
                        
                        # Apply custom content formatting
                        doc.page_content = self.get_json_content(record)
                    
                    documents_by_type[support_type].extend(json_docs)
                    logger.info(f"Loaded {len(json_docs)} tickets from JSON file: {json_file}")
                    
                except Exception as e:
                    logger.error(f"Error loading JSON file {json_file}: {e}")
            else:
                logger.warning(f"JSON file not found: {json_file}")
            
            # Load XML file if it exists
            xml_file = self.data_path / f"{file_prefix}_tickets.xml"
            if xml_file.exists():
                xml_docs = self.load_xml_tickets(xml_file, support_type)
                documents_by_type[support_type].extend(xml_docs)
            else:
                logger.warning(f"XML file not found: {xml_file}")
        
        # Validate unique ticket IDs across all documents
        for support_type, docs in documents_by_type.items():
            for doc in docs:
                ticket_id = doc.metadata.get('ticket_id')
                if ticket_id in all_ticket_ids:
                    raise ValueError(f"Duplicate ticket ID found: {ticket_id}")
                all_ticket_ids.add(ticket_id)
        
        logger.info(f"Successfully loaded {len(all_ticket_ids)} unique tickets across all support types")
        return documents_by_type



    def create_documents(self) -> Dict[str, List[Document]]:
        """
        Load and process all support tickets into LangChain Document objects.
        
        Returns:
            Dict[str, List[Document]]: Dictionary with support types as keys and lists of Document objects as values
        """
        return self.load_tickets()
