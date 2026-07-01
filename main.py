import argparse
import asyncio
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Two-stage NLP pipeline: DistilBERT pre-filter + LLM structured extraction.",
    )
    parser.add_argument(
        "--stage",
        choices=["prefilter", "extract", "all"],
        default="all",
        help=(
            "'prefilter' — DistilBERT binary pre-filter (no API cost). "
            "'extract' — LLM structured extraction on positives. "
            "'all' — run both stages end-to-end. (default: all)"
        ),
    )
    return parser.parse_args()


async def main() -> None:
    args = _parse_args()

    if args.stage in ("prefilter", "all"):
        from src.container import build_prefilter_pipeline

        logger.info("=== Stage 1/2: DistilBERT Pre-filter ===")
        build_prefilter_pipeline().run()

    if args.stage in ("extract", "all"):
        from src.container import extraction_pipeline

        logger.info("=== Stage 2/2: LLM Structured Extraction ===")
        await extraction_pipeline.run()

    logger.info("=== Pipeline complete ===")


def run() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    run()
