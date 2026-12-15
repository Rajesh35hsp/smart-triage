
from backend.agents import get_openai_client

def main() -> None:
    client = get_openai_client()
    print("Successfully created OpenAI client:", client)


if __name__ == "__main__":
    main()