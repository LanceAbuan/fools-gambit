const cards = [...document.querySelectorAll("[data-open]")];

document.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  const index = Number(event.key);
  if (index >= 1 && index <= cards.length) {
    window.location.href = cards[index - 1].getAttribute("href");
  }
});