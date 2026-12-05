"""Compatibility at the language-only native tracker boundary."""

from .base import AdapterConfigurationError


class JointNLTLanguageTracker:
    """Satisfy an unused annotation argument without exposing a target box.

    Upstream JointNLT.initialize unconditionally reads init_bbox. In JOINT
    mode it passes this only to grounding_resize's returned annotation,
    which initialize discards. Image resizing, grounding, and the initial
    tracking state depend exclusively on the full image and language.
    """

    def __init__(self, tracker):
        if tracker.test_method != "JOINT":
            raise AdapterConfigurationError("Language-only JointNLT requires TEST_METHOD=JOINT")
        self.tracker = tracker

    @property
    def state(self):
        return self.tracker.state

    def initialize(self, image, info):
        if any(key in info for key in ("init_bbox", "circular_init_bbox", "init_segments")):
            raise AdapterConfigurationError("Ground-truth boxes are forbidden in language mode")
        return self.tracker.initialize(image, dict(info, init_bbox=[0.0, 0.0, 1.0, 1.0]))

    def track(self, image, info=None):
        return self.tracker.track(image, info)


class MVLMLanguageTracker:
    """Run full-image grounding on frame one in native template-free mode.

    Upstream's template-free encoder ignores the template, but initialize()
    still allocates it from a required box. Use the image extent as a fixed
    placeholder, then run the native global-search step on the same frame.
    The first reported box is therefore a prediction, never the placeholder.
    """

    def __init__(self, tracker):
        if not tracker.template_free or not tracker.network.encoder.body.template_free:
            raise AdapterConfigurationError("Language-only MVLM requires the template-free encoder")
        if not tracker.multi_modal_language or not tracker.use_nlp:
            raise AdapterConfigurationError("Language-only MVLM requires language conditioning")
        self.tracker = tracker

    @property
    def state(self):
        return self.tracker.state

    def initialize(self, image, info):
        if any(key in info for key in ("init_bbox", "circular_init_bbox", "init_segments")):
            raise AdapterConfigurationError("Ground-truth boxes are forbidden in language mode")
        height, width = image.shape[:2]
        self.tracker.initialize(image, dict(info, init_bbox=[0.0, 0.0, float(width), float(height)]))
        return self.tracker.track(image)

    def track(self, image, info=None):
        return self.tracker.track(image, info)
