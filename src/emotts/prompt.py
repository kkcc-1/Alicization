"""Chat-format prompt of Fish S2-Pro: system = instruction (+ reference transcript and codes), user = [tag]text."""

# whole-line emotion -> the Fish tag the model was tuned on
EMOTION_TAGS = {"joy": "happy", "anger": "angry", "sadness": "sad", "surprise": "surprised"}


def encode_prompt(model, text, emotion=None, reference_text=None, reference_codes=None):
    from fish_speech.content_sequence import TextPart, VQPart
    from fish_speech.conversation import Conversation, Message

    if (reference_text is None) != (reference_codes is None):
        raise ValueError("Reference text and codes must be provided together")
    if reference_codes is None:
        system = [TextPart(text="convert the provided text to speech", cal_loss=False)]
    else:
        system = [TextPart(text="convert the provided text to speech reference to the following:\n\nText:\n", cal_loss=False),
                  TextPart(text="<|speaker:0|>" + reference_text, cal_loss=False),
                  TextPart(text="\n\nSpeech:\n", cal_loss=False),
                  VQPart(codes=reference_codes.cpu(), cal_loss=False)]
    target = "<|speaker:0|>" + (f"[{EMOTION_TAGS[emotion]}]" if emotion else "") + text
    conversation = Conversation(messages=[
        Message(role="system", parts=system, cal_loss=False),
        Message(role="user", parts=[TextPart(text=target, cal_loss=False)], cal_loss=False),
        Message(role="assistant", parts=[], cal_loss=False, modality="voice", add_im_end=False)])
    encoded, _, _ = conversation.encode_for_inference(model.tokenizer, num_codebooks=model.config.num_codebooks)
    return encoded
