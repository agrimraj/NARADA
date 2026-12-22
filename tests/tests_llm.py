from intelligence.llm import generate_question


def main():
    conversation = """
Speaker A: My favourite planet is Saturn.
Speaker B: Why Saturn?
Speaker A: Because of its beautiful rings.
Speaker B: What do you like about its rings?
Speaker A: They look beautiful and fascinating.
Speaker B: Have you ever wanted to visit Saturn?
Speaker A: Definitely! I would love to see its rings up close.
"""

    print("\n========== NARADA LLM TEST ==========\n")

    answer = generate_question(
        conversation,
        user_speaker="B"
    )

    print("\n========== NARADA RESPONSE ==========\n")

    if answer:
        print(answer)
    else:
        print("NARADA could not generate a response.")


if __name__ == "__main__":
    main()