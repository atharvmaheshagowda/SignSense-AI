"""Desktop GUI entry point for SignSense AI."""

from __future__ import annotations

import sys
import tkinter as tk

from src.ui import SignSenseApp


def main() -> int:
    """Launch the SignSense AI Tkinter desktop application."""
    root = tk.Tk()
    SignSenseApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
