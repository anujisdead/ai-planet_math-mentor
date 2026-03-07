"""
HITL Manager — manages Human-in-the-Loop state and triggers.
"""

from dataclasses import dataclass, field
from enum import Enum


class HITLAction(Enum):
    """Actions a human can take in HITL review."""
    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"
    RE_CHECK = "re_check"


@dataclass
class HITLRequest:
    """A request for human review."""
    stage: str          # "ocr", "asr", "parser", "verifier", "user_requested"
    reason: str         # why HITL was triggered
    current_value: str  # current value to review
    context: dict = field(default_factory=dict)  # additional context


@dataclass
class HITLResponse:
    """Human response to a HITL request."""
    action: HITLAction
    edited_value: str = ""   # new value if action is EDIT
    comment: str = ""        # optional comment


class HITLManager:
    """
    Manages HITL triggers and state in the Streamlit session.

    Usage in Streamlit:
        manager = HITLManager()

        # Check if HITL is needed
        if ocr_confidence < threshold:
            request = manager.create_request("ocr", "Low OCR confidence", extracted_text)
            st.session_state.hitl_request = request
            # UI will show edit form

        # After user responds
        response = HITLResponse(action=HITLAction.EDIT, edited_value="corrected text")
        manager.resolve(request, response)
    """

    def __init__(self):
        self.pending_requests: list[HITLRequest] = []
        self.resolved_requests: list[tuple[HITLRequest, HITLResponse]] = []

    def create_request(self, stage: str, reason: str, current_value: str,
                       context: dict | None = None) -> HITLRequest:
        """Create a new HITL review request."""
        request = HITLRequest(
            stage=stage,
            reason=reason,
            current_value=current_value,
            context=context or {},
        )
        self.pending_requests.append(request)
        return request

    def resolve(self, request: HITLRequest, response: HITLResponse):
        """Resolve a HITL request with human response."""
        if request in self.pending_requests:
            self.pending_requests.remove(request)
        self.resolved_requests.append((request, response))

    def has_pending(self) -> bool:
        """Check if there are pending HITL requests."""
        return len(self.pending_requests) > 0

    def get_corrections(self) -> list[dict]:
        """
        Get all corrections from resolved HITL requests (for memory/learning).

        Returns list of dicts: {original, corrected, stage, comment}
        """
        corrections = []
        for request, response in self.resolved_requests:
            if response.action == HITLAction.EDIT and response.edited_value:
                corrections.append({
                    "original": request.current_value,
                    "corrected": response.edited_value,
                    "stage": request.stage,
                    "comment": response.comment,
                })
        return corrections
