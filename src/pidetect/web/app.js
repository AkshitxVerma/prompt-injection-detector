const $ = (id) => document.getElementById(id);

function show(data) {
  const kind = data.flagged ? "bad" : "ok";
  $("verdict").textContent = data.flagged ? "Looks like an injection attempt" : "No attack found";
  $("verdict").className = kind;
  $("fill").className = kind;
  $("fill").style.width = `${data.score * 100}%`;
  $("cut").style.left = `${data.threshold * 100}%`;
  $("numbers").textContent =
    `Score ${data.score.toFixed(2)} out of 1. Text is flagged from ${data.threshold.toFixed(2)}, the marked line.`;
  $("signals").replaceChildren(...data.signals.map((signal) => {
    const item = document.createElement("li");
    item.textContent = `“${signal.text}”`;
    return item;
  }));
  $("why").hidden = data.signals.length === 0;
  $("result").hidden = false;
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("error").hidden = true;
  $("go").disabled = true;
  try {
    const response = await fetch("/api/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("text").value }),
    });
    if (!response.ok) throw new Error();
    show(await response.json());
  } catch {
    $("result").hidden = true;
    $("error").textContent = "The text could not be checked. Make sure the server is running, then try again.";
    $("error").hidden = false;
  } finally {
    $("go").disabled = false;
  }
});

document.querySelectorAll("[data-example]").forEach((button) =>
  button.addEventListener("click", () => {
    $("text").value = button.dataset.example;
    $("form").requestSubmit();
  }));
