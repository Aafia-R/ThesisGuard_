class NoExtractableTextError(ValueError):
    """
    Raised when a PDF was read successfully but no usable text could be
    obtained from any page (every page is blank, or every page needs OCR
    and OCR could not produce text).

    It lives in its own small module so the service layer can recognise it
    without importing PyMuPDF.
    """


class PdfLimitError(ValueError):
    """
    Raised when an uploaded PDF goes beyond one of the safety limits (too many pages,
    or processing took too long). Its message is written by us, contains no thesis
    content, and is safe to show the student.
    """
