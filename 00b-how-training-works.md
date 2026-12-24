## How training works, in plain English

A language model learns by playing one game billions of times: guess the next piece of text.

**The model is a very large adjustable function.** It takes some text in and puts out a guess about what comes next. Its behaviour is set by its parameters: millions to trillions of numbers, like dials on a mixing desk. At the start, every dial is set at random, so the guesses are noise.

**Text is cut into tokens first.** A token is a common chunk of text: a word, part of a word, or a punctuation mark. "Unbelievable" might become "un", "believ" and "able". The model sees only a sequence of token numbers, and its guess is a probability for every token in its vocabulary.

**Each guess is scored.** Show the model "The cat sat on the" and the real next word, "mat". If it gave "mat" a high probability, it scores well. If it was confident in "piano", it scores badly. This score is called the loss. Think of it as how surprised the model was by the truth.

**Then every dial is nudged.** Calculus tells us, for each of the billions of dials, which direction would have made the right answer slightly more likely. Every dial moves a tiny step that way. This is gradient descent. One step barely changes anything. Repeated over trillions of tokens, it adds up to a model that writes fluently.

**Why guessing teaches so much.** To predict the next word well, you need grammar. To predict it in a physics paper, you need some physics. To predict the end of a mystery, you need to track who did what. Nobody programs these skills in. They are the cheapest way to get the guesses right, so the dials settle into them. What the model learns is bounded by the text it reads, which is why gathering and cleaning data is a large part of the work.

**Scale is a budget decision.** Training cost is roughly the number of parameters times the number of tokens read. A bigger model can learn more, but each step costs more. More text gives it more to learn from. For a fixed budget, there is a best balance between the two, and published studies give a starting point. A run can take days or months on specialised chips, so its size is planned before it starts.

**Progress is checked on unseen text.** A slice of text is held back and never trained on. If the loss on that slice keeps falling, the model is learning patterns rather than memorising pages. Because one big run is so expensive, the decisions are tested first on small models, where a mistake costs minutes, not months.

**Pre-training makes a base model.** The result continues any text in a plausible way, but it isn't yet an assistant. Ask it a question and it might write more questions. Later, much cheaper stages show it examples of helpful answers and reward the responses people prefer. That turns a capable text-continuer into something that follows instructions.

**What can go wrong.** Bad or duplicated data teaches bad habits. Test questions that leak into the training text make results look better than they are. A run can become unstable and lose days of progress. Most of this book is about preventing, detecting and recovering from those failures.

In short: cut text into tokens, guess the next one, measure the surprise, nudge every number to be less surprised, and repeat until the budget runs out. The rest is engineering, and the rest of this book.
