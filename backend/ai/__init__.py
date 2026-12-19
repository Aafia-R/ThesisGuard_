"""
ThesisGuard's AI layer. Every model call goes through AIService.run_task:
registered tasks only, typed and classified inputs, the data-policy gate,
strict output validation and mechanical grounding. Providers receive only the
assembled messages: no tools, files, database or network access of their own.
"""
