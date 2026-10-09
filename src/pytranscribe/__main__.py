"""Allow ``python -m pytranscribe ...``; background workers are started this way."""

from pytranscribe.cli.main import main

raise SystemExit(main())
