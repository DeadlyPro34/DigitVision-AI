"""Build the academic report from the verified results and actual UI captures."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
SCREENSHOTS = ROOT / "screenshots" / "submission"
OUTPUT = ROOT / "DigitVision_AI_Project_Report.pdf"
TITLE = "DigitVision AI — Explainable Deep Learning System for Handwritten Digit and Mathematical Expression Recognition"
STUDENT = ["[Student name]", "[Enrollment number]", "[Institution]", "[Department]", "[Academic year]", "[Supervisor]"]
FIGURES = [
    ("overview", "Overview dashboard"),
    ("single-digit", "Single-digit recognition"),
    ("multi-digit", "Multi-digit recognition"),
    ("math-problem", "Mathematical expression recognition"),
    ("decorative-14", "Decorative number 14 with color extraction"),
    ("rotated-number", "Rotated handwritten number with manual correction"),
    ("invalid-input", "Invalid input rejection"),
    ("model-analytics", "Model Analytics"),
    ("model-comparison", "CNN and ANN comparison"),
    ("explainable-ai", "Grad-CAM and convolutional feature maps"),
    ("dataset-explorer", "MNIST Dataset Explorer"),
    ("prediction-history", "Prediction History in the isolated demonstration session"),
]


def read_json(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def build():
    metrics = read_json("submission_verification.json")
    cnn, ann = metrics["models"]["cnn"], metrics["models"]["ann"]
    validator = read_json("validator_metrics.json")
    operators = read_json("operator_metrics.json")
    history = read_json("training_history.json")
    for filename, _ in FIGURES:
        if not (SCREENSHOTS / (filename + ".png")).is_file():
            raise FileNotFoundError("Missing actual screenshot: " + filename)
    styles = getSampleStyleSheet()
    ink = colors.HexColor("#17243D")
    accent = colors.HexColor("#4F46A5")
    muted = colors.HexColor("#526176")
    body = ParagraphStyle("ReportBody", parent=styles["BodyText"], fontSize=10.5, leading=16, textColor=ink, spaceAfter=9)
    heading = ParagraphStyle("ReportHeading", parent=styles["Heading2"], fontSize=16, leading=21, textColor=accent, spaceBefore=12, spaceAfter=7)
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], fontSize=25, leading=33, textColor=ink, alignment=TA_CENTER)
    caption = ParagraphStyle("ReportCaption", parent=body, fontSize=9, leading=13, textColor=muted, alignment=TA_CENTER)
    story = []

    def p(text):
        story.append(Paragraph(text, body))

    def section(name, text):
        story.append(Paragraph(name, heading))
        p(text)

    def table(rows, widths):
        cells = [[Paragraph(escape(str(cell)), body) for cell in row] for row in rows]
        obj = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        obj.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9E8F8")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), 1, accent),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(obj)
        story.append(Spacer(1, 5 * mm))

    story.extend([Spacer(1, 32 * mm), Paragraph("ACADEMIC PROJECT REPORT", caption),
                  Spacer(1, 12 * mm), Paragraph(TITLE, title), Spacer(1, 20 * mm)])
    table([["Field", "Details"]] + list(zip(
        ["Student", "Enrollment", "Institution", "Department", "Academic year", "Supervisor"], STUDENT
    )), [52 * mm, 112 * mm])
    story.append(PageBreak())

    section("1. Abstract", f"DigitVision AI is a Streamlit application for recognizing handwritten digits and arithmetic expressions. "
            f"The saved CNN correctly classified {cnn['correct']:,} of {metrics['samples']:,} MNIST test images "
            f"({cnn['accuracy']:.2%}) in an independent evaluation of the local artifacts. The application also includes "
            "image preprocessing, segmentation, input validation and visual explanations.")
    section("2. Introduction", "Handwriting varies in stroke width, position and shape. Convolutional networks learn spatial features from labeled examples. The application combines a digit classifier with image processing to handle several input formats.")
    section("3. Problem statement", "A classifier trained on centered grayscale digits cannot directly interpret arbitrary photographs or expressions. Inputs may contain rotation, colored ink, clutter, multiple characters or non-digit marks.")
    section("4. Project objectives", "Recognize single and multiple digits, interpret arithmetic expressions, reject implausible inputs, expose preprocessing stages and explain model activations. Preserve the ability to inspect predictions and local history.")
    section("5. Technologies", "Python, TensorFlow and Keras, NumPy, pandas, OpenCV, Pillow, scikit-learn, Streamlit, Plotly, SQLite, pytest and ReportLab are used in the project.")
    story.append(PageBreak())

    section("6. Dataset", "MNIST contains 60,000 training and 10,000 test images of digits 0–9. Each 28 × 28 grayscale image is stored as a label and 784 integer pixel values. The training CSV is distributed in three parts with checksums and can be reassembled using the included utility. MNIST is attributed to LeCun, Cortes and Burges under CC BY-SA 3.0. Synthetic validator negatives and operator inputs are exported as CSV from the current generators and seeds. Original in-memory arrays were not saved.")
    section("7. System architecture", "The Streamlit interface sends drawings or uploads to the recognition dispatcher. Uploaded images undergo orientation handling and foreground extraction. Segmentation orders regions from left to right. Character preprocessing feeds the validator and CNN. Expression mode also uses an operator classifier and an arithmetic parser. Accepted results can be stored in local SQLite history.")
    table([["Component", "Responsibility"], ["Interface", "Input, controls, charts and explanations"],
           ["Preprocessing", "Foreground extraction, thresholding and normalization"],
           ["Recognition", "Region segmentation, validation, digit and operator inference"],
           ["Persistence", "Local prediction history and feedback"]], [48 * mm, 116 * mm])
    section("8. CNN architecture", "The digit CNN uses 3 × 3 convolution layers with 32, 64 and 128 filters. Batch normalization and max pooling follow the first two convolutions. Flattening feeds a 128-unit dense layer, dropout and a 10-class softmax output. Training includes random rotation, translation and zoom. The saved model contains "
            f"{cnn['parameters']:,} parameters.")
    section("9. Training", f"The recorded run completed {history['epochs_completed']} epochs. "
            "Training uses Adam and sparse categorical cross-entropy with a stratified validation split. The saved history and evaluation files record the original training results.")
    story.append(PageBreak())

    section("10. Image preprocessing", "The upload pipeline estimates foreground and background, applies configurable thresholding and noise reduction, crops each region, preserves aspect ratio, centers the digit in a 28 × 28 image and normalizes pixels for inference.")
    section("11. Single-digit recognition", "Single mode isolates one region and checks digit plausibility with the binary validator. The CNN returns class probabilities. Multiple regions or rejected validation can prevent a final prediction.")
    section("12. Multi-digit segmentation", "Contours and bounding boxes identify candidate regions. Regions are ordered by horizontal position and processed individually. Touching strokes and clutter can cause ambiguity or rejection.")
    section("13. Mathematical expressions", "Expression mode groups character regions, classifies digits and operators, then parses the resulting expression with the local arithmetic parser. The operator classifier covers +, −, ×, ÷ and =. Recognition errors can change the calculated result.")
    section("14. HSV color extraction", "Color-Based Extraction uses hue, saturation and brightness tolerances to isolate selected ink. Hue ranges can wrap around the red boundary. The decorative example uses a synthetic colored scene from the automated tests.")
    section("15. Orientation correction", "Uploads are normalized using EXIF orientation. Manual controls provide quarter turns, reset and fine rotation. Optional automatic ranking combines geometry, segmentation, validation and CNN confidence. Close 0° and 180° scores keep the normalized original for manual review. Optional deskew estimates a shared baseline.")
    story.append(PageBreak())

    section("16. Invalid input detection", f"The binary validator distinguishes digits from generated non-digit examples. Its recorded accuracy was {validator['test_accuracy']:.2%} "
            f"on {validator['held_out_digit_samples'] + validator['held_out_non_digit_samples']:,} held-out samples. "
            "This does not establish accuracy on arbitrary real photographs.")
    section("17. CNN and ANN comparison", f"The saved CNN scored {cnn['accuracy']:.2%} and the saved ANN {ann['accuracy']:.2%} on the same 10,000 test rows. "
            "The ANN flattens the input and uses dense layers. The CNN preserves spatial neighborhoods through convolutions.")
    table([["Metric", "CNN", "ANN"],
           ["Correct", cnn["correct"], ann["correct"]],
           ["Accuracy", f"{cnn['accuracy']:.2%}", f"{ann['accuracy']:.2%}"],
           ["Weighted F1", f"{cnn['f1_weighted']:.4f}", f"{ann['f1_weighted']:.4f}"],
           ["Cross-entropy", f"{cnn['loss']:.4f}", f"{ann['loss']:.4f}"],
           ["Parameters", cnn["parameters"], ann["parameters"]]], [60 * mm, 52 * mm, 52 * mm])
    section("18. Explainable AI", "Grad-CAM averages gradients of the target class with respect to a selected convolutional layer, then weights the layer activations to produce a heatmap. Feature maps display individual normalized activations. These views describe model behavior and do not prove correctness.")
    section("19. Evaluation results", f"Independent evaluation used normalized local test CSV pixels and the stored models without training. "
            f"The recorded operator accuracy was {operators['test_accuracy']:.2%} on {operators['test_samples']:,} synthetic test examples. "
            "Model hashes and measured results are in reports/submission_verification.json.")
    story.append(PageBreak())

    section("20. Functional testing", "The final pytest run completed with 53 passed and 218 warnings in 93.98 seconds. Warnings came from dependency deprecations. Tests cover preprocessing, validation, segmentation, orientation, expressions, color extraction, persistence and dispatch. The reported 14 manual cases were not independently supplied as a separate checklist.")
    section("21. Application screenshots", "The following images were captured from a running local Streamlit instance using the saved models. Recognition examples use held-out MNIST digits or test fixtures. The isolated demonstration instance has its own prediction database. Screenshots show actual outputs.")
    section("22. Limitations", "MNIST accuracy does not measure performance on arbitrary handwriting, photographs or full expressions. Touching characters, clutter and ambiguous 6/9 or 180° orientations remain difficult. The operator model uses synthetic symbols. Grad-CAM can be coarse at low spatial resolution.")
    section("23. Future scope", "A larger labeled collection of real photographs and handwritten expressions could support external evaluation. Future studies could measure calibration and orientation accuracy across writers and devices.")
    section("24. Conclusion", "The project integrates trained classification models with image processing and an interactive interface. The saved CNN achieved 99.07% accuracy on the MNIST test set. The application provides inspectable processing stages and supports manual correction when inputs are ambiguous.")
    section("25. References", "LeCun, Y., Cortes, C. and Burges, C. J. C. The MNIST Database of Handwritten Digits. "
            "http://yann.lecun.com/exdb/mnist/<br/>"
            "LeCun, Y. et al. Gradient-Based Learning Applied to Document Recognition. Proceedings of the IEEE, 1998. DOI 10.1109/5.726791.<br/>"
            "Selvaraju, R. R. et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization, 2017. arXiv:1610.02391.<br/>"
            "Keras MNIST documentation: https://keras.io/api/datasets/mnist/ . License: https://creativecommons.org/licenses/by-sa/3.0/")

    for index, (filename, label) in enumerate(FIGURES, 1):
        story.append(PageBreak())
        story.append(Paragraph("Figure " + str(index) + ". " + label, heading))
        img = Image(str(SCREENSHOTS / (filename + ".png")))
        scale = min(170 * mm / img.imageWidth, 218 * mm / img.imageHeight)
        img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
        story.append(img)
        story.append(Spacer(1, 4 * mm))
        story.append(Paragraph("Actual local application capture. Recognition examples use demonstration inputs.", caption))

    def decorate(canvas, doc):
        width, height = A4
        canvas.setStrokeColor(accent)
        canvas.line(20 * mm, height - 16 * mm, width - 20 * mm, height - 16 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(muted)
        canvas.drawString(20 * mm, height - 13 * mm, "DIGITVISION AI  /  ACADEMIC PROJECT")
        canvas.drawRightString(width - 20 * mm, 12 * mm, str(doc.page))

    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=22 * mm, bottomMargin=20 * mm, title=TITLE, author="DigitVision AI")
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return OUTPUT


if __name__ == "__main__":
    print(build())
