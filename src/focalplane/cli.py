"""The `focalplane-view` command: build the 3D viewer of a configuration file and open it in the browser.

    focalplane-view configs/must.yaml
    focalplane-view configs/must.yaml --alignment common_sphere

The page is served on this machine at http://127.0.0.1:PORT/ until Ctrl-C, so the same command works on a remote
machine: in a VS Code terminal the page opens in the local browser and VS Code forwards the port; over plain ssh,
forward it with `ssh -L PORT:localhost:PORT host` and open the printed address.
"""
import argparse
import errno
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from .focalplane import FocalPlane
from .populate import ALIGNMENTS

PORT = 8766


def main(argv=None):
    """Write the viewer of a configuration file, serve it and open it in the browser (see the module docstring).

    Parameters
    ----------
    argv : list of str, optional
        The command-line arguments; `sys.argv[1:]` when None.
    """
    parser = argparse.ArgumentParser(prog="focalplane-view", description="Build the 3D viewer of a focal plane and "
                                     "open it in the browser.")
    parser.add_argument("config", help="YAML configuration file, e.g. configs/must.yaml")
    parser.add_argument("--alignment", choices=list(ALIGNMENTS), help="use this alignment instead of the file's")
    parser.add_argument("--mesh", type=int, default=24, help="defocus colours on mesh² triangles per module "
                        "(default 24)")
    parser.add_argument("-o", "--output", help="HTML file to write (default figures/CONFIG.html, "
                        "figures/CONFIG_ALIGNMENT.html with --alignment)")
    parser.add_argument("--port", type=int, default=PORT, help=f"port to serve on (default {PORT}, another free "
                        "port when it is taken)")
    parser.add_argument("--no-serve", action="store_true", help="only write the HTML file")
    args = parser.parse_args(argv)

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.alignment:
        config["alignment"] = args.alignment
    name = Path(args.config).stem + (f"_{args.alignment}" if args.alignment else "")
    path = FocalPlane.from_dict(config).view(args.output or Path("figures") / name, mesh=args.mesh)
    print(f"wrote {path}", flush=True)
    if args.no_serve:
        return

    httpd = server(path, args.port)
    url = f"http://127.0.0.1:{httpd.server_port}/"
    print(f"viewer at {url}  (Ctrl-C to stop)", flush=True)
    if has_browser():
        webbrowser.open(url)
    with httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def server(path, port: int = PORT) -> ThreadingHTTPServer:
    """A server on 127.0.0.1 that answers / with the HTML file `path`, read again at each request.

    Parameters
    ----------
    path : str or Path
        The viewer's HTML file.
    port : int, optional
        Port to listen on; another free port when it is taken, any free port when 0.

    Returns
    -------
    ThreadingHTTPServer
        Not started: call its `serve_forever`.
    """
    path = Path(path)

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] != "/":
                self.send_error(404)
                return
            page = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *args):          # no line per request
            pass

    try:
        return ThreadingHTTPServer(("127.0.0.1", port), Page)
    except OSError as error:
        if error.errno != errno.EADDRINUSE or port == 0:
            raise
        return ThreadingHTTPServer(("127.0.0.1", 0), Page)


def has_browser() -> bool:
    """Whether `webbrowser.open` reaches a graphical browser: a desktop, or the browser VS Code sets in its terminals.

    Without one, `webbrowser` would start a text browser (lynx, w3m) inside the terminal.
    """
    return sys.platform in ("darwin", "win32") or any(os.environ.get(name) for name in
                                                      ("BROWSER", "DISPLAY", "WAYLAND_DISPLAY"))


if __name__ == "__main__":
    main()
