"""Allow running as `python -m pdf_chatbot`."""

from .cli import main
import sys

if __name__ == "__main__":
    sys.exit(main())
