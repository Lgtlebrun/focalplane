"""The `focalplane-view` command: build the 3D viewer of a configuration file and open it in the browser.

    focalplane-view configs/must.yaml
    focalplane-view configs/must.yaml --alignment axial_sphere

The page is served on this machine at http://127.0.0.1:PORT/ until Ctrl-C, so the same command works on a remote
machine: in a VS Code terminal the page opens in the local browser and VS Code forwards the port; over plain ssh,
forward it with `ssh -L PORT:localhost:PORT host` and open the printed address. While served, the page's alignment
list places the modules again with another alignment (at /scene?alignment=NAME).
"""
import argparse
import dataclasses
import errno
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import yaml

from .focalplane import FocalPlane
from .populate import ALIGNMENTS
from .scene import scene_json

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
    focal_plane = FocalPlane.from_dict(config)
    path = focal_plane.view(args.output or Path("figures") / name, mesh=args.mesh)
    print(f"wrote {path}", flush=True)
    print(summary_line(focal_plane), flush=True)
    if args.no_serve:
        return

    httpd = server(path, args.port, focal_plane, args.mesh)
    url = f"http://127.0.0.1:{httpd.server_port}/"
    print(f"viewer at {url}  (Ctrl-C to stop)", flush=True)
    if has_browser():
        webbrowser.open(url)
    with httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def summary_line(focal_plane) -> str:
    """The focal plane's main numbers in one line: worst defocus, area in focus and smallest body clearance.

    Parameters
    ----------
    focal_plane : FocalPlane

    Returns
    -------
    str
    """
    summary = focal_plane.summary()
    line = (f"{focal_plane.alignment}: worst defocus {1e3 * summary['worst']:.1f} µm (module "
            f"{summary['worst_module']}), {100 * summary['in_focus']:.1f} % of the reachable area within "
            f"±{1e3 * focal_plane.tolerance:.0f} µm")
    if focal_plane.module.body_length is not None:
        line += f", smallest body clearance {focal_plane.clearances()[1].min():.3f} mm"
    return line


def server(path, port: int = PORT, focal_plane=None, mesh: int = 24) -> ThreadingHTTPServer:
    """A server on 127.0.0.1 that answers / with the HTML file `path`, read again at each request.

    With a focal plane, /scene?alignment=NAME answers with the viewer data (`scene.scene_json`) of that focal plane
    placed with alignment NAME, computed once per alignment; an alignment that cannot be placed answers 400 with the
    reason.

    Parameters
    ----------
    path : str or Path
        The viewer's HTML file.
    port : int, optional
        Port to listen on; another free port when it is taken, any free port when 0.
    focal_plane : FocalPlane, optional
        The focal plane of the viewer, placed again for /scene.
    mesh : int, optional
        The defocus colours are drawn on mesh² triangles per module.

    Returns
    -------
    ThreadingHTTPServer
        Not started: call its `serve_forever`.
    """
    path = Path(path)
    scenes, lock = {}, threading.Lock()

    def scene(alignment: str) -> bytes:
        if alignment not in ALIGNMENTS:
            raise ValueError(f"unknown alignment '{alignment}': choose one of {', '.join(ALIGNMENTS)}")
        with lock:                             # one placement at a time, each once
            if alignment not in scenes:
                placed = (focal_plane if alignment == focal_plane.alignment
                          else dataclasses.replace(focal_plane, alignment=alignment))
                scenes[alignment] = scene_json(placed, mesh).encode()
            return scenes[alignment]

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                self.answer(path.read_bytes(), "text/html")
            elif url.path == "/scene" and focal_plane is not None:
                try:
                    self.answer(scene(parse_qs(url.query).get("alignment", [""])[0]), "application/json")
                except ValueError as error:
                    self.answer(str(error).encode(), "text/plain", 400)
            else:
                self.send_error(404)

        def answer(self, body: bytes, kind: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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
