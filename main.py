from Concept_chain import chain as diagnostic_chain
from adaptive_chain import chain as adaptive_chain
from concept_vector import retrieve_context

print("\n=== Autonomous Education Coach ===\n")

while True:

    query = input("Student request (q to quit): ")

    if query.lower() == "q":
        break

    context = retrieve_context(query)

    try:
        structured_diag = diagnostic_chain.invoke({
            "query": query,
            "context": context
        })

    except Exception as e:
        print("\nDiagnostic parsing failed:")
        print(e)
        continue

    print("\n--- Diagnostic Output ---\n")
    print(structured_diag)

    try:
        adaptive_response = adaptive_chain.invoke({
            "history": str(structured_diag),
            "question": query
        })

        print("\n--- Adaptive Challenge Generated ---\n")
        print(adaptive_response)

    except Exception as e:
        print("\nAdaptive agent failed:")
        print(e)

        # THANK YOU