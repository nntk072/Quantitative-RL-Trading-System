"""Apply the address-space limit before replacing this process with the model server."""

import os
import resource
import sys


def main() -> None:
    """Run the operator-configured server with an inherited address-space limit."""
    limit = int(sys.argv[1])
    executable = sys.argv[2]
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    os.execve(executable, [executable, "serve"], dict(os.environ))


if __name__ == "__main__":
    main()
