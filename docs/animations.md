# LLM math in motion

Each animation uses values you can calculate by hand. Watch once, then predict the next frame before checking the worked explanation. The GIFs loop without audio. The text below covers the same examples.

## 1. Softmax and temperature

![Animated probability bars for three tokens at temperatures 1, 0.5, and 2](../assets/animations/softmax-temperature.gif)

The model gives tokens A, B, and C fixed scores of 3, 2, and 0.5. Divide each score by the temperature, take its exponential, and divide by the sum so the probabilities add to 1. At temperature 1, token A has about 69% probability. Lower temperature makes the scores farther apart before softmax, so A rises to about 88% at temperature 0.5. At temperature 2, A drops to about 53% and the other tokens become more likely.

**Try it.** If all three scores are equal, what happens when you change temperature? Each token stays at one third because scaling preserves the tie. [Language-model fundamentals](foundations/llm-fundamentals.md)

## 2. Token-average loss

![Animated grid comparison of 10 tokens at loss 2.0 and 90 tokens at loss 1.0, giving a token mean of 1.10](../assets/animations/token-weighted-loss.gif)

The first microbatch has 10 supervised tokens averaging 2 units of loss, giving a total of 20. The second has 90 averaging 1, giving a total of 90. Divide the combined loss, 110, by the combined token count, 100, to get 1.10. Averaging the two microbatch means directly gives 1.50 because it gives each microbatch equal weight.

**Try it.** If each batch instead had 50 supervised tokens, both averaging methods would give 1.50. [Training math and gradient accumulation](training/optimization-and-training-math.md#03-gradient-accumulation-normalization)

## 3. PPO clipping

![Animated PPO objective curves for positive and negative advantage, with clipping thresholds at 0.8 and 1.2](../assets/animations/ppo-clipping.gif)

The horizontal axis is the new action probability divided by the old action probability. Advantage is how well the sampled action performed relative to a baseline. PPO takes the smaller of two contributions: the original ratio times advantage, or the ratio limited to 0.8 through 1.2 times advantage. With advantage +1, the curve flattens beyond 1.2. With advantage −1, it flattens below 0.8 because the multiplication reverses which term is smaller. These thresholds change the objective's incentive. The actual probability ratio can move beyond them.

**Try it.** At ratio 0.5 and advantage −1, compare −0.5 and −0.8. PPO uses −0.8. [PPO and policy gradients](alignment/ppo-and-policy-gradients.md)

## Render the animations

Install the opt-in dependencies in a Python virtual environment, then run these commands from the repository root. The renderer creates three 960 × 540 GIFs in the assets directory. The scenes use Manim's Cairo renderer and ordinary text, so the diagrams need no LaTeX installation.

~~~bash
python -m pip install -r animations/requirements.txt
python animations/render.py
~~~

If your platform needs native Cairo or Pango packages, follow the Manim Community installation instructions. To contribute a scene, explain the inputs and expected result and include a text description for readers who skip motion. [Manim installation guide](https://docs.manim.community/en/stable/installation.html) · [Scene source](../animations/llm_math.py) · [Contribution guide](../CONTRIBUTING.md)
