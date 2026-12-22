// Images and settings live in IndexedDB; the sandbox prefixes the database name per app.
const open = new Promise((resolve, reject) => {
  const request = indexedDB.open("artgate", 1);
  request.onupgradeneeded = () => {
    request.result.createObjectStore("images", { keyPath: "id", autoIncrement: true });
    request.result.createObjectStore("settings");
  };
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});

async function run(mode, use, store = "images") {
  const db = await open;
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, mode);
    const request = use(tx.objectStore(store));
    tx.oncomplete = () => resolve(request.result);
    tx.onerror = tx.onabort = () => reject(tx.error);
  });
}

export const allImages = () => run("readonly", (s) => s.getAll());
export const addImage = (name, bytes) => run("readwrite", (s) => s.add({ name, bytes }));
export const removeImage = (id) => run("readwrite", (s) => s.delete(id));
export const clearImages = () => run("readwrite", (s) => s.clear());
export const loadSettings = () => run("readonly", (s) => s.get("all"), "settings");
export const saveSettings = (value) => run("readwrite", (s) => s.put(value, "all"), "settings");
