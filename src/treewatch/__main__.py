"""`python -m treewatch <command>`: the CLI without the treewatch.exe launcher.

On Windows with Smart App Control a freshly built launcher can be blocked; this runs the same
commands through the Python interpreter.
"""

from treewatch.cli import main

main()
