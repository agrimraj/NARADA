from intelligence.conversation import Conversation


conversation = Conversation(user_speaker="B")

conversation.add_turn("A", "I love astrophysics.")

conversation.add_turn("B", "What got you interested?")

conversation.add_turn("A", "A documentary about black holes.")

print("========== CONVERSATION ==========")

print(conversation.get_history())

print(
    "Other participant:",
    conversation.get_other_speaker()
)
print("\n========== NARADA SUGGESTION ==========")

suggestion = conversation.generate_suggestion()

print(suggestion)
print("\n========== TEST 2: USER SPEAKS ==========")

conversation.add_turn(
    "B",
    "I find the science fascinating too."
)

result = conversation.generate_suggestion()
print("Result:", result)


print("\n========== TEST 3: NO NEW TURN ==========")

result = conversation.generate_suggestion()
print("Result:", result)