// Images live in IndexedDB; the sandbox prefixes the database name per app.
const open = new Promise((resolve, reject) => {
  const request = indexedDB.open("artgate", 1);
  request.onupgradeneeded = () =>
    request.result.createObjectStore("images", { keyPath: "id", autoIncrement: true });
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});

async function run(mode, use) {
  const db = await open;
  return new Promise((resolve, reject) => {
    const tx = db.transaction("images", mode);
    const request = use(tx.objectStore("images"));
    tx.oncomplete = () => resolve(request.result);
    tx.onerror = tx.onabort = () => reject(tx.error);
  });
}

export const allImages = () => run("readonly", (s) => s.getAll());
export const addImage = (name, bytes) => run("readwrite", (s) => s.add({ name, bytes }));
export const removeImage = (id) => run("readwrite", (s) => s.delete(id));
export const clearImages = () => run("readwrite", (s) => s.clear());
