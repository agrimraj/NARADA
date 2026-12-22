from intelligence.llm import generate_question

conversation = """
Speaker A: I have always wanted to work in astrophysics.

Speaker B: What got you interested in it?

Speaker A: I watched a documentary about black holes
when I was younger.

Speaker B: What did you find so fascinating about them?

Speaker A: The idea that gravity can be so strong
that even light cannot escape still fascinates me.
"""

result = generate_question(
    conversation=conversation,
    user_speaker="B"
)

print("\n========== NARADA ==========")
print("Raw response:", repr(result))