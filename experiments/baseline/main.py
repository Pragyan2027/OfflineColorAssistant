
import cv2
import csv
import time
import argparse

from pathlib import Path
from src.object_detector import ObjectDetector
from src.image_processor import process_image


SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tiff", ".tif"
}


def process_file(image_path, detector):

    start_time = time.perf_counter()

    try:
        image = cv2.imread(str(image_path))

        response = process_image(
            image, detector
        )

    except Exception as error:

        print(f"Error processing {image_path}: {error}")

        response = "Unable to process this image."

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return {
        "image": image_path.name,
        "response": response,
        "time_taken_seconds": round(
            elapsed_time, 4
        )
    }


def process_folder(input_folder, output_file, detector):

    input_folder = Path(input_folder)
    output_file = Path(output_file)

    if not input_folder.is_dir():
        print("Input folder does not exist.")
        return

    images = sorted([
        path for path in input_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    if not images:
        print("No supported images found.")
        return

    output_file.parent.mkdir(
        parents=True, exist_ok=True
    )

    total_time = 0

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "image",
                "response",
                "time_taken_seconds"
            ]
        )

        writer.writeheader()

        for index, image_path in enumerate(images, 1):

            result = process_file(
                image_path, detector
            )

            writer.writerow(result)

            total_time += result["time_taken_seconds"]

            print(
                f"[{index}/{len(images)}] "
                f"{result['image']}"
            )

            print(f"Response: {result['response']}")

            print(
                f"Time: "
                f"{result['time_taken_seconds']} seconds\n"
            )

    print("Batch processing completed.")
    print(f"Images processed: {len(images)}")
    print(f"Total processing time: {total_time:.4f} seconds")

    print(
        f"Average time per image: "
        f"{total_time / len(images):.4f} seconds"
    )

    print(f"CSV saved to: {output_file}")


def main():

    parser = argparse.ArgumentParser(
        description="Offline Color Assistant"
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--image",
        help="Path to a single image"
    )

    group.add_argument(
        "--input",
        help="Path to a folder of images"
    )

    parser.add_argument(
        "--output",
        default="results/results.csv",
        help="Path to output CSV file"
    )

    args = parser.parse_args()

    print("Loading local object detection model...")

    detector = ObjectDetector()

    if args.image:

        result = process_file(
            Path(args.image), detector
        )

        print(f"\nResponse: {result['response']}")

        print(
            f"Time taken: "
            f"{result['time_taken_seconds']} seconds"
        )

    else:

        process_folder(
            args.input,
            args.output,
            detector
        )


if __name__ == "__main__":
    main()
