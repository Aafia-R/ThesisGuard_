import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { DOCUMENT, USER, documentRoutes, fail, mockApi, ok, renderApp } from "./helpers";

const pdf = () => new File(["%PDF-1.4"], "thesis.pdf", { type: "application/pdf" });

describe("authentication", () => {
  it("signs in with the existing JWT login and shows the student's documents", async () => {
    const api = mockApi({
      "POST /auth/login": ok({ access_token: "abc", token_type: "bearer" }),
      "GET /auth/me": ok(USER),
      "GET /documents/": ok([]),
    });
    renderApp("/login", { signedIn: false });
    await userEvent.type(screen.getByLabelText("Email"), "student@example.com");
    await userEvent.type(screen.getByLabelText("Password"), "correct horse");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("heading", { name: "My Theses" })).toBeInTheDocument();
    expect(api.calls.find((c) => c.path === "/auth/me")?.headers.Authorization).toBe("Bearer abc");
    expect(sessionStorage.getItem("thesisguard.token")).toBe("abc");
    expect(JSON.stringify({ ...sessionStorage })).not.toContain("correct horse"); // the password is never stored
  });

  it("shows a clear message for wrong credentials", async () => {
    mockApi({ "POST /auth/login": fail(401, "INVALID_CREDENTIALS") });
    renderApp("/login", { signedIn: false });
    await userEvent.type(screen.getByLabelText("Email"), "student@example.com");
    await userEvent.type(screen.getByLabelText("Password"), "wrongpass");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("don't match an account");
  });

  it("checks the password length before registering", async () => {
    const api = mockApi({});
    renderApp("/register", { signedIn: false });
    await userEvent.type(screen.getByLabelText("Email"), "new@example.com");
    await userEvent.type(screen.getByLabelText(/Password/), "short");
    await userEvent.click(screen.getByRole("button", { name: "Create account" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("at least 8 characters");
    expect(api.calls).toHaveLength(0);
  });

  it("sends a student with an expired session back to sign in", async () => {
    mockApi({ "GET /auth/me": ok(USER), "GET /documents/": fail(401, "INVALID_TOKEN", "Token expired.") });
    renderApp("/");
    expect(await screen.findByRole("heading", { name: "Sign In" })).toBeInTheDocument();
    expect(screen.queryByText(/session has expired/)).toBeNull();                 // minimal sign-in page: no banner
    expect(screen.queryByText(/Prepare for your thesis defence/)).toBeNull();
    expect(sessionStorage.getItem("thesisguard.token")).toBeNull();
  });

  it("redirects to sign in without a token", async () => {
    mockApi({});
    renderApp("/documents/7", { signedIn: false });
    expect(await screen.findByRole("heading", { name: "Sign In" })).toBeInTheDocument();
  });
});

describe("documents and upload", () => {
  it("shows an empty state", async () => {
    mockApi({ "GET /auth/me": ok(USER), "GET /documents/": ok([]) });
    renderApp("/");
    expect(await screen.findByText("No theses yet")).toBeInTheDocument();
  });

  it("shows an error state when documents cannot be loaded", async () => {
    mockApi({ "GET /auth/me": ok(USER), "GET /documents/": fail(500, "INTERNAL_ERROR") });
    renderApp("/");
    expect(await screen.findByRole("alert")).toHaveTextContent("Something went wrong on the server");
  });

  it("uploads, processes and opens the new thesis", async () => {
    const api = mockApi({
      "GET /auth/me": ok(USER),
      "GET /documents/": ok([]),
      "POST /documents/upload": ok({ ...DOCUMENT, processing_status: "pending" }, 201),
      "POST /documents/7/process": ok(DOCUMENT),
      "GET /documents/7": ok(DOCUMENT),
      "GET /documents/7/analysis": ok({ document_id: 7, aspects: [], latest_attempts: [] }),
      "GET /documents/7/questions": ok({ question_set: null, questions: [] }),
      "GET /documents/7/viva/sessions": ok([]),
    });
    renderApp("/");
    await screen.findByText("No theses yet");
    await userEvent.upload(screen.getByLabelText("Choose PDF…"), pdf());
    expect(await screen.findByRole("heading", { name: "Overview", level: 1 })).toBeInTheDocument();
    expect(screen.queryByText("my-thesis.pdf")).toBeNull(); // the file name is not shown inside a thesis
    expect(screen.getByRole("link", { name: "Back to my theses" })).toHaveAttribute("href", "/");
    expect(screen.queryByText(/\d+ pages/)).toBeNull();                                  // no "Ready · N pages" line
    expect(await screen.findByText("Read your thesis")).toBeInTheDocument();
    const upload = api.calls.find((c) => c.path === "/documents/upload")!;
    expect(upload.body).toBeInstanceOf(FormData);
    expect((upload.body as FormData).get("file")).toBeInstanceOf(File);
    expect(api.count("POST /documents/7/process")).toBe(1);
  });

  it("shows the backend's reason when an upload is refused", async () => {
    mockApi({
      "GET /auth/me": ok(USER),
      "GET /documents/": ok([]),
      "POST /documents/upload": fail(413, "FILE_TOO_LARGE", "The file is larger than 20 MB."),
    });
    renderApp("/");
    await screen.findByText("No theses yet");
    await userEvent.upload(screen.getByLabelText("Choose PDF…"), pdf());
    expect(await screen.findByRole("alert")).toHaveTextContent("larger than 20 MB");
  });

  it("refuses non-PDF files without contacting the server", async () => {
    const api = mockApi({ "GET /auth/me": ok(USER), "GET /documents/": ok([]) });
    renderApp("/");
    await screen.findByText("No theses yet");
    const input = screen.getByLabelText("Choose PDF…");
    await userEvent.upload(input, new File(["x"], "notes.docx"), { applyAccept: false });
    expect(await screen.findByRole("alert")).toHaveTextContent("PDF theses only");
    expect(api.count("POST /documents/upload")).toBe(0);
  });

  it("reports a processing failure with the backend's explanation", async () => {
    mockApi({
      "GET /auth/me": ok(USER),
      "GET /documents/": ok([]),
      "POST /documents/upload": ok({ ...DOCUMENT, processing_status: "pending" }, 201),
      "POST /documents/7/process": ok({ ...DOCUMENT, processing_status: "failed", processing_error: "The PDF has no readable text." }),
    });
    renderApp("/");
    await screen.findByText("No theses yet");
    await userEvent.upload(screen.getByLabelText("Choose PDF…"), pdf());
    expect(await screen.findByRole("alert")).toHaveTextContent("no readable text");
  });

  it("shows 'not found or not yours' for another student's document", async () => {
    mockApi({ "GET /auth/me": ok(USER), "GET /documents/99": fail(404, "DOCUMENT_NOT_FOUND", "Document not found.") });
    renderApp("/documents/99");
    expect(await screen.findByText("Thesis not found")).toBeInTheDocument();
    expect(screen.getByText(/isn't yours/)).toBeInTheDocument();
  });

  it("deletes a thesis only after confirmation", async () => {
    const api = mockApi(
      documentRoutes({
        "GET /documents/7/analysis": ok({ document_id: 7, aspects: [], latest_attempts: [] }),
        "GET /documents/7/questions": ok({ question_set: null, questions: [] }),
        "GET /documents/7/viva/sessions": ok([]),
        "DELETE /documents/7": { status: 204 },
        "GET /documents/": ok([]),
      }),
    );
    renderApp("/documents/7");
    await userEvent.click(await screen.findByRole("button", { name: "Delete thesis" }));
    expect(api.count("DELETE /documents/7")).toBe(0);
    await userEvent.click(screen.getByRole("button", { name: "Yes, delete" }));
    await waitFor(() => expect(api.count("DELETE /documents/7")).toBe(1));
    expect(await screen.findByText("No theses yet")).toBeInTheDocument();
  });
});

describe("my theses list", () => {
  it("shows only the thesis name, and a badge only when something needs doing", async () => {
    mockApi({
      "GET /auth/me": ok(USER),
      "GET /documents/": ok([
        { ...DOCUMENT, id: 7, original_filename: "ready.pdf", processing_status: "completed" },
        { ...DOCUMENT, id: 8, original_filename: "broken.pdf", processing_status: "failed" },
      ]),
    });
    renderApp("/");
    expect(await screen.findByRole("link", { name: "ready.pdf" })).toBeInTheDocument();
    expect(screen.queryByText(/Uploaded|KB|\d+ pages/)).toBeNull();
    expect(screen.queryByText("Ready")).toBeNull();
    expect(screen.getByText("Processing failed")).toBeInTheDocument();
    expect(screen.getByText("1.")).toBeInTheDocument();
    expect(screen.getByText("2.")).toBeInTheDocument();
  });
});
