//! People: faces across the library grouped into persons by their SFace descriptors, with names
//! you give them. Names are remembered (with the person's average descriptor) in
//! `<config dir>/stillscraft/people.json`, so a named person is recognised in new folders too.
//! Everything stays on this computer.

use serde::{Deserialize, Serialize};

use crate::faces::{SAME_PERSON, similarity_of};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Named {
    pub name: String,
    pub centroid: Vec<f32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PeopleDb {
    pub named: Vec<Named>,
}

impl PeopleDb {
    fn path() -> std::path::PathBuf {
        dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("stillscraft").join("people.json")
    }
    pub fn load() -> PeopleDb {
        std::fs::read_to_string(Self::path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }
    pub fn save(&self) -> anyhow::Result<()> {
        let p = Self::path();
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(p, serde_json::to_string(self)?)?;
        Ok(())
    }
    /// Name a person (or rename): stored with their descriptor so they are found again later.
    pub fn set_name(&mut self, centroid: &[f32], name: &str) {
        self.named.retain(|n| similarity_of(&n.centroid, centroid) < SAME_PERSON + 0.1);
        if !name.trim().is_empty() {
            self.named.push(Named { name: name.trim().to_string(), centroid: centroid.to_vec() });
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Person {
    pub id: usize,
    pub name: Option<String>,
    pub centroid: Vec<f32>,
    /// photos this person is in
    pub photos: usize,
    /// a good face to show: (entry id, face index, face area)
    pub cover: (usize, usize, f32),
}

fn normalise(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// Group faces into people. `faces` holds (entry id, face index, descriptor, face area).
/// Returns the people (most photographed first) and, per input face, its person id.
pub fn cluster(faces: &[(usize, usize, &[f32], f32)], db: &PeopleDb) -> (Vec<Person>, Vec<Option<usize>>) {
    let mut people: Vec<Person> = Vec::new();
    let mut sums: Vec<Vec<f32>> = Vec::new();
    let mut assign = vec![None; faces.len()];
    // larger faces first: they give cleaner descriptors to seed each person
    let mut order: Vec<usize> = (0..faces.len()).filter(|&i| faces[i].2.len() == 128).collect();
    order.sort_by(|a, b| faces[*b].3.total_cmp(&faces[*a].3));
    for i in order {
        let (eid, fi, emb, area) = faces[i];
        let best = people.iter().enumerate().map(|(k, p)| (k, similarity_of(&p.centroid, emb))).max_by(|a, b| a.1.total_cmp(&b.1));
        let k = match best {
            Some((k, s)) if s > SAME_PERSON => k,
            _ => {
                people.push(Person { id: people.len(), name: None, centroid: emb.to_vec(), photos: 0, cover: (eid, fi, area) });
                sums.push(vec![0.0; 128]);
                people.len() - 1
            }
        };
        for (s, v) in sums[k].iter_mut().zip(emb) {
            *s += v;
        }
        let mut c = sums[k].clone();
        normalise(&mut c);
        people[k].centroid = c;
        assign[i] = Some(k);
    }
    // photos per person (a person counts once per photo)
    let mut seen = std::collections::HashSet::new();
    for (i, a) in assign.iter().enumerate() {
        if let Some(k) = a
            && seen.insert((faces[i].0, *k))
        {
            people[*k].photos += 1;
        }
    }
    // names you gave before
    for p in &mut people {
        p.name = db
            .named
            .iter()
            .map(|n| (n, similarity_of(&n.centroid, &p.centroid)))
            .filter(|(_, s)| *s > SAME_PERSON)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(n, _)| n.name.clone());
    }
    // most photographed first; keep ids stable as indices into the sorted list
    let mut idx: Vec<usize> = (0..people.len()).collect();
    idx.sort_by(|a, b| people[*b].photos.cmp(&people[*a].photos).then(a.cmp(b)));
    let mut remap = vec![0; people.len()];
    for (new, old) in idx.iter().enumerate() {
        remap[*old] = new;
    }
    let mut sorted: Vec<Person> = idx.iter().map(|&o| people[o].clone()).collect();
    for (n, p) in sorted.iter_mut().enumerate() {
        p.id = n;
    }
    let assign = assign.into_iter().map(|a| a.map(|k| remap[k])).collect();
    (sorted, assign)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(seed: usize) -> Vec<f32> {
        let mut x: Vec<f32> = (0..128).map(|i| (((i * 7 + seed * 13) % 17) as f32 - 8.0) * if (i + seed) % 3 == 0 { 1.0 } else { 0.2 }).collect();
        normalise(&mut x);
        x
    }

    #[test]
    fn groups_the_same_person_and_names_them() {
        let a = v(1);
        let mut a2 = a.clone();
        a2[0] += 0.05;
        normalise(&mut a2);
        let b = v(5);
        let faces = vec![(1, 0, a.as_slice(), 0.1), (2, 0, a2.as_slice(), 0.05), (3, 0, b.as_slice(), 0.02)];
        let mut db = PeopleDb::default();
        let (p, asg) = cluster(&faces, &db);
        assert_eq!(p.len(), 2);
        assert_eq!(asg[0], asg[1]);
        assert_ne!(asg[0], asg[2]);
        assert_eq!(p[asg[0].unwrap()].photos, 2);
        db.set_name(&p[asg[0].unwrap()].centroid, "Noa");
        let (p, asg) = cluster(&faces, &db);
        assert_eq!(p[asg[0].unwrap()].name.as_deref(), Some("Noa"));
        assert_eq!(p[asg[2].unwrap()].name, None);
    }
}
