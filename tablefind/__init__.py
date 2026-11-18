"""tablefind: find tables in PDFs and read their rows and columns, using the
PDF's own words and drawn lines. No PyTorch or GPU needed. MIT licence."""

from .api import Table, TableFinder, find_tables

__all__ = ["Table", "TableFinder", "find_tables", "__version__"]
__version__ = "0.1.0"
