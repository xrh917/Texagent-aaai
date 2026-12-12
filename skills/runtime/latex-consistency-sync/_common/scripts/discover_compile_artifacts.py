import argparse
import importlib.util
import json
from pathlib import Path


def _load_convert_module():
    module_path = Path(__file__).with_name("convert_venue_template.py")
    spec = importlib.util.spec_from_file_location("venue_template_conversion_convert_venue_template", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load conversion module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover compile artifacts inside a venue-conversion workspace.")
    parser.add_argument("--root", required=True, help="Workspace root to scan.")
    parser.add_argument("--limit", type=int, default=10, help="Maximum number of candidates per artifact type.")
    parser.add_argument("--render-pages", type=int, default=0, help="Render the first N pages of the newest PDF candidate.")
    parser.add_argument("--render-dpi", type=int, default=144, help="DPI for rendered page PNGs.")
    parser.add_argument("--render-dir", help="Directory for rendered page images. Defaults to <root>/.compile_artifacts/pages.")
    parser.add_argument("--output-json", help="Optional path to write the manifest JSON.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        raise SystemExit(f"Root does not exist: {root}")

    module = _load_convert_module()
    render_dir = Path(args.render_dir).resolve() if args.render_dir else None
    manifest = module.discover_compile_artifacts(
        root=root,
        limit=args.limit,
        render_pages=args.render_pages,
        render_dpi=args.render_dpi,
        render_dir=render_dir,
    )
    payload = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"

    if args.output_json:
        output_path = Path(args.output_json).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
