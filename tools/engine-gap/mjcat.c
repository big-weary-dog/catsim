// The few MuJoCo calls the engine-gap probe needs, behind plain pointers, so Rust need not mirror MuJoCo's
// structs (src/physcat/mj.rs loads this at run time). Built by tools/engine-gap/build.sh.
#include <mujoco/mujoco.h>
#include <stdlib.h>
#include <string.h>

typedef struct { mjModel* m; mjData* d; } Cat;

void* mjc_new(const char* xml, int len, char* err, int errlen) {
  mjVFS vfs;
  mj_defaultVFS(&vfs);
  if (mj_addBufferVFS(&vfs, "cat.xml", xml, len)) { strncpy(err, "vfs", errlen); return NULL; }
  mjModel* m = mj_loadXML("cat.xml", &vfs, err, errlen);
  mj_deleteVFS(&vfs);
  if (!m) return NULL;
  Cat* c = malloc(sizeof(Cat));
  c->m = m;
  c->d = mj_makeData(m);
  return c;
}
void mjc_free(void* p) { Cat* c = p; mj_deleteData(c->d); mj_deleteModel(c->m); free(c); }
void mjc_sizes(void* p, int* out) { Cat* c = p; out[0] = c->m->nq; out[1] = c->m->nv; out[2] = c->m->ngeom; out[3] = c->m->njnt; }
int mjc_id(void* p, int type, const char* name) { return mj_name2id(((Cat*)p)->m, type, name); }
const char* mjc_geom_name(void* p, int g) { const char* s = mj_id2name(((Cat*)p)->m, mjOBJ_GEOM, g); return s ? s : ""; }
void mjc_joint(void* p, int j, int* qadr, int* vadr) { Cat* c = p; *qadr = c->m->jnt_qposadr[j]; *vadr = c->m->jnt_dofadr[j]; }
double* mjc_ptr(void* p, int which) {
  Cat* c = p;
  switch (which) {
    case 0: return c->d->qpos;
    case 1: return c->d->qvel;
    case 2: return c->d->qfrc_applied;
    case 3: return c->d->qacc;
    case 4: return c->m->dof_armature;
    case 5: return c->d->qacc_warmstart;
  }
  return NULL;
}
void mjc_step(void* p) { Cat* c = p; mj_step(c->m, c->d); }
void mjc_forward(void* p) { Cat* c = p; mj_forward(c->m, c->d); }
int mjc_ncon(void* p) { return ((Cat*)p)->d->ncon; }
// Contact i: its geoms, gap, and the force on geom2 from geom1, world.
void mjc_contact(void* p, int i, int* geoms, double* dist, double* force) {
  Cat* c = p;
  const mjContact* k = &c->d->contact[i];
  mjtNum f[6];
  mj_contactForce(c->m, c->d, i, f);
  mju_mulMatTVec(force, k->frame, f, 3, 3);
  geoms[0] = k->geom[0]; geoms[1] = k->geom[1];
  *dist = k->dist;
}
// Constraint knobs. Contacts: every geom's solref and solimp (the width kept). Limits: every joint's.
void mjc_contact_params(void* p, double r0, double r1, double d0, double d1) {
  mjModel* m = ((Cat*)p)->m;
  for (int g = 0; g < m->ngeom; g++) {
    m->geom_solref[2*g] = r0; m->geom_solref[2*g+1] = r1;
    m->geom_solimp[5*g] = d0; m->geom_solimp[5*g+1] = d1;
  }
}
void mjc_limit_params(void* p, double r0, double r1, double d0, double d1) {
  mjModel* m = ((Cat*)p)->m;
  for (int j = 0; j < m->njnt; j++) {
    m->jnt_solref[2*j] = r0; m->jnt_solref[2*j+1] = r1;
    m->jnt_solimp[5*j] = d0; m->jnt_solimp[5*j+1] = d1;
  }
}
void mjc_cone(void* p, int elliptic, double impratio) {
  mjModel* m = ((Cat*)p)->m;
  m->opt.cone = elliptic ? mjCONE_ELLIPTIC : mjCONE_PYRAMIDAL;
  m->opt.impratio = impratio;
}
void mjc_no_refsafe(void* p) { ((Cat*)p)->m->opt.disableflags |= mjDSBL_REFSAFE; }
