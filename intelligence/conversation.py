class Conversation:
    def generate_suggestion(self):
        if not self.turns:
            return None
        if len(self.turns) == self.last_suggestion_turn_count:
            print("No new conversation turns.")
            return self.last_suggestion
        latest_turn = self.turns[-1]
        # Mark this turn as processed
        self.last_suggestion_turn_count = len(self.turns)
        if latest_turn["speaker"] == self.user_speaker:
            print("Waiting for the other participant.")
            return self.last_suggestion
        from intelligence.llm import generate_question
        history = self.get_history()
        suggestion = generate_question(
            conversation=history,
            user_speaker=self.user_speaker
            )
        if suggestion:
            self.last_suggestion = suggestion
            return suggestion

    def __init__(self, user_speaker):

        self.user_speaker = user_speaker
        self.turns = []
        self.last_suggestion = None
        self.last_suggestion_turn_count = 0

    def add_turn(self, speaker, text):

        turn = {
            "speaker": speaker,
            "text": text
        }

        self.turns.append(turn)

    def get_history(self):

        history = ""

        for turn in self.turns:

            history += (
                f"Speaker {turn['speaker']}: "
                f"{turn['text']}\n"
            )

        return history

    def get_other_speaker(self):

        for turn in reversed(self.turns):

            if turn["speaker"] != self.user_speaker:
                return turn["speaker"]

        return None