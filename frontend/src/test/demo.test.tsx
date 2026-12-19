import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { DOCUMENT, USER, mockApi, ok, renderApp } from "./helpers";

describe("keyless demo", () => {
  it("shows the demo notice and adds the sample thesis in one click", async () => {
    const api = mockApi({
      "GET /health": ok({ status: "healthy", demo_mode: true }),
      "GET /auth/me": ok(USER),
      "GET /documents/": ok([]),
      "POST /documents/sample": ok({ ...DOCUMENT, original_filename: "sample_thesis.pdf", processing_status: "pending" }, 201),
      "POST /documents/7/process": ok({ ...DOCUMENT, original_filename: "sample_thesis.pdf" }),
      "GET /documents/7": ok({ ...DOCUMENT, original_filename: "sample_thesis.pdf" }),
      "GET /documents/7/analysis": ok({ document_id: 7, aspects: [], latest_attempts: [] }),
    });
    renderApp("/");
    expect(await screen.findByText("Demo mode")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Try the sample thesis" }));
    await waitFor(() => expect(api.count("POST /documents/7/process")).toBe(1));
    expect(api.count("POST /documents/sample")).toBe(1);
  });
});
