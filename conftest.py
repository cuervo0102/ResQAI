# Keep pytest away from the manual scripts: they run code on import (map loading, real API calls).
collect_ignore = ["scripts", "venv"]
