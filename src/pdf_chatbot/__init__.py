"""pdf-chatbot — modular PDF-to-chatbot pipeline.

Default stack: local Ollama with LFM3-Omni (chat) + nomic-embed-text (embeddings).
The embedder and chat model are fully modular — swap in any API by subclassing
the base classes in :mod:`pdf_chatbot.models.base` or using the generic HTTP
clients in :mod:`pdf_chatbot.models.custom`.
"""

__version__ = "0.2.0"
